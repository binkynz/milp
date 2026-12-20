//! Adaptive per-worker tree cutting-plane controller and node cut-round execution.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use milp_core::problem::{column, objective};
use milp_core::space::{self, validity};
use milp_core::{clock, domain, row_origin};
use milp_cuts::cuts::tree_policy;
use milp_cuts::cuts::{gomory, pool, pool_select, round, scheduler, separate, settings};
use milp_exact::{number, value};
use milp_model::kernel::{cut, metrics, regime, structure};
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;
use milp_simplex::solve as simplex_solve;

use crate::branch::{self, candidate_lazy, eval, state, store, trail};

pub(super) const MIN_TREE_CUT_WORK_SUB_TICKS: u64 =
    clock::DetClock::work_units_to_sub_ticks(16_384);

/// Persistent cross-node tree cutting-plane ROI, work-share, bound-proximity, and per-family
/// adaptive backoff controller owned per worker.
#[derive(Clone, Debug, Default)]
pub(crate) struct TreeCutController {
    pub(super) cum_tree_cuts_sub: u64,
    cum_node_lp_sub: u64,
    pub(super) family_tracker: tree_policy::TreeFamilyTracker,
    pub(super) nodes_observed: u64,
    explicit_global_dual_bound: Option<number::Rational>,
    best_observed_dual_bound: Option<number::Rational>,
    initial_lp_rows: usize,
    initial_lp_nnz: usize,
    last_added_rows: usize,
    last_added_nnz: usize,
    search_regime: regime::SearchRegime,
}

impl TreeCutController {
    pub(crate) fn sync_reset_if_cleared(&mut self, state: &scheduler::CutSchedulerState) {
        if self.nodes_observed > 0
            && state.rounds_completed == 0
            && state.total_work_spent == 0
            && state.zero_rounds == 0
            && state.stagnant_rounds == 0
            && state.cuts_active
        {
            *self = Self::default();
        }
    }

    pub(crate) fn record_node_lp_work(&mut self, node_lp_sub: u64) {
        self.cum_node_lp_sub = self.cum_node_lp_sub.saturating_add(node_lp_sub);
    }

    /// Updates the coordinator-supplied global dual bound used for bound-distance gating.
    pub(crate) fn set_global_dual_bound(&mut self, bound: Option<&number::Rational>) {
        self.explicit_global_dual_bound = bound.cloned();
    }

    /// Updates the coordinator-supplied deterministic [`regime::SearchRegime`] snapshot.
    pub(crate) const fn set_regime(&mut self, search_regime: regime::SearchRegime) {
        self.search_regime = search_regime;
    }

    pub(super) fn observe_node_bound(&mut self, node_lb: Option<&number::Rational>) {
        if let Some(lb) = node_lb
            && self
                .best_observed_dual_bound
                .as_ref()
                .is_none_or(|cur| lb < cur)
        {
            self.best_observed_dual_bound = Some(lb.clone());
        }
    }

    fn effective_global_dual_bound(&self) -> Option<&number::Rational> {
        self.explicit_global_dual_bound
            .as_ref()
            .or(self.best_observed_dual_bound.as_ref())
    }

    pub(super) fn update_lp_footprint(
        &mut self,
        initial_rows: usize,
        initial_nnz: usize,
        active_rows: usize,
        active_nnz: usize,
    ) {
        self.initial_lp_rows = initial_rows.max(1);
        self.initial_lp_nnz = initial_nnz.max(1);
        self.last_added_rows = active_rows;
        self.last_added_nnz = active_nnz;
    }

    pub(super) fn record_tree_cut_scan_work(&mut self, scan_sub: u64) {
        self.cum_tree_cuts_sub = self.cum_tree_cuts_sub.saturating_add(scan_sub);
    }

    pub(super) fn lp_size_snapshot(&self) -> Option<tree_policy::LpSizeSnapshot> {
        if self.initial_lp_rows == 0 || self.initial_lp_nnz == 0 {
            return None;
        }
        Some(tree_policy::LpSizeSnapshot::new(
            self.initial_lp_rows,
            self.initial_lp_nnz,
            self.initial_lp_rows.saturating_add(self.last_added_rows),
            self.initial_lp_nnz.saturating_add(self.last_added_nnz),
        ))
    }

    fn work_share_allows(&self, cuts_policy: policy::CutsPolicy) -> bool {
        let tree_pol = tree_policy::TreeCutPolicy::from_policy(cuts_policy);
        self.cum_tree_cuts_sub
            < tree_pol
                .total_work_allowance_with_regime(self.cum_node_lp_sub, Some(&self.search_regime))
    }

    pub(super) fn refresh_density_decision(
        &self,
        cuts_policy: policy::CutsPolicy,
        decision: &mut tree_policy::NodeCutDecision,
    ) {
        let Some(snap) = self.lp_size_snapshot() else {
            return;
        };
        let tree_pol = tree_policy::TreeCutPolicy::from_policy(cuts_policy);
        let headroom = tree_policy::DensityHeadroom::compute(snap, &tree_pol);
        let regime_scale =
            (0.35 + 1.00 * self.search_regime.steering().dual_weight).clamp(0.35, 1.35);
        decision.density_headroom = headroom;
        decision.budget_scale =
            (decision.bound_weight * headroom.headroom_factor() * regime_scale).clamp(0.0, 1.0);
    }

    pub(super) fn evaluate_node(
        &mut self,
        cuts_policy: policy::CutsPolicy,
        depth: u32,
        node_lb: Option<&number::Rational>,
        incumbent_bound: Option<&number::Rational>,
        domination_mode: tree_policy::IncumbentDominationMode,
        state: &mut scheduler::CutSchedulerState,
    ) -> tree_policy::NodeCutDecision {
        self.observe_node_bound(node_lb);
        if cuts_policy.enabled.is_on()
            && cuts_policy.node_rounds.get() > 0
            && cuts_policy.family_bits != 0
        {
            self.nodes_observed = self.nodes_observed.saturating_add(1);
        }
        let global_bound = self.effective_global_dual_bound().cloned();
        let lp_size = self.lp_size_snapshot();
        let input =
            tree_policy::TreeCutEligibilityInput::new(cuts_policy, depth, self.nodes_observed)
                .with_bounds(node_lb, global_bound.as_ref(), incumbent_bound)
                .with_domination_mode(domination_mode)
                .with_lp_size(lp_size)
                .with_work(self.cum_node_lp_sub, self.cum_tree_cuts_sub)
                .with_regime(Some(self.search_regime));
        let decision = scheduler::CutLoopController::is_node_eligible(&input, &self.family_tracker);
        state.cuts_active = !matches!(
            decision.eligibility,
            tree_policy::NodeCutEligibility::PolicyDisabled
                | tree_policy::NodeCutEligibility::WorkShareExhausted
        );

        decision
    }

    #[cfg(test)]
    pub(super) fn can_separate_node(
        &mut self,
        cuts_policy: policy::CutsPolicy,
        depth: u32,
        state: &mut scheduler::CutSchedulerState,
    ) -> Option<u32> {
        let decision = self.evaluate_node(
            cuts_policy,
            depth,
            None,
            None,
            tree_policy::IncumbentDominationMode::EqualPermitted,
            state,
        );
        decision
            .is_eligible()
            .then_some(decision.active_family_bits)
    }

    pub(super) fn build_node_controller(
        &self,
        cuts_policy: policy::CutsPolicy,
        depth: u32,
        ctx: &state::LevelContext,
        node_lp_sub: u64,
        init_lb: Option<number::Rational>,
        cut_pool: &pool::CutPool,
    ) -> scheduler::CutLoopController {
        let baseline_lp = node_lp_sub.max(MIN_TREE_CUT_WORK_SUB_TICKS);
        let init_rows = ctx.problems.problem.constraints().linear_count().max(1);
        let init_nnz = ctx.problems.kernel_model.total_nnz().max(1);
        let ranked = self.family_tracker.ranked_families(cuts_policy.family_bits);
        let mut ctrl = scheduler::CutLoopController::new(
            cuts_policy,
            scheduler::ContextMode::TreeNode { depth },
            init_rows,
            ctx.problems.problem.columns().len().max(1),
            baseline_lp,
            init_lb,
        )
        .with_lp_baseline(init_rows, init_nnz)
        .with_family_order(&ranked);
        if cut_pool.total_accepted() > 0 {
            ctrl.seed_from_pool_history(cut_pool.accepted_by_slot());
        }

        ctrl
    }

    pub(super) fn node_round_budget(
        &self,
        controller: &scheduler::CutLoopController,
        decision: &tree_policy::NodeCutDecision,
        state: &scheduler::CutSchedulerState,
    ) -> scheduler::RoundBudget {
        let mut budget = controller.next_round_budget();
        let density_scale_milli =
            usize::try_from(decision.density_headroom.scale_budget_milli()).unwrap_or(1_000);
        if budget.cuts_remaining > 0 {
            budget.cuts_remaining = budget
                .cuts_remaining
                .saturating_mul(density_scale_milli)
                .div_ceil(1_000)
                .max(1);
        }
        if budget.nnz_remaining > 0 {
            budget.nnz_remaining = budget
                .nnz_remaining
                .saturating_mul(density_scale_milli)
                .div_ceil(1_000)
                .max(1);
        }
        let scale_ppm_f = (decision.budget_scale.clamp(0.0, 1.0) * 1_000_000.0).round();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "scale_ppm_f is explicitly clamped to [0.0, 1_000_000.0]"
        )]
        let scale_ppm = (scale_ppm_f as u64).clamp(1, 1_000_000);
        let scaled_work = u64::try_from(
            u128::from(budget.work_remaining).saturating_mul(u128::from(scale_ppm)) / 1_000_000,
        )
        .unwrap_or(budget.work_remaining);
        let stall_shift = state
            .zero_rounds
            .saturating_add(state.stagnant_rounds)
            .min(2);
        let shifted = (scaled_work >> stall_shift).max(1);
        budget.work_remaining = shifted.min(decision.work_allowance_sub_ticks);

        budget
    }

    pub(super) fn record_round_outcome(
        &mut self,
        req: eval::RelaxSolveRequest<'_>,
        init_lb: Option<&number::Rational>,
        round_stats: NodeCutRoundStats,
        resolved_lp: Option<&session::LpOutcome>,
        cut_state: (
            &mut scheduler::CutLoopController,
            &mut scheduler::CutSchedulerState,
        ),
    ) {
        let (controller, state) = cut_state;
        self.cum_tree_cuts_sub = self.cum_tree_cuts_sub.saturating_add(round_stats.sep_work);
        self.cum_node_lp_sub = self
            .cum_node_lp_sub
            .saturating_add(round_stats.lp_resolve_work);
        self.last_added_rows = round_stats.added_rows;
        self.last_added_nnz = round_stats.added_nnz;

        state.rounds_completed = state.rounds_completed.saturating_add(1);
        state.total_cuts_applied = state
            .total_cuts_applied
            .saturating_add(round_stats.applied_total);
        state.total_nnz_applied = state
            .total_nnz_applied
            .saturating_add(round_stats.nnz_applied);
        state.total_work_spent = self.cum_tree_cuts_sub;

        let cancelled = clock::CancelToken::flag_cancelled(req.cancel);
        let domination_mode = incumbent_domination_mode(req.ctx);
        let (round_val, post_lb) = evaluate_tree_cut_round_value(
            req.ctx,
            req.mip.cuts,
            init_lb,
            req.incumbent_bound,
            domination_mode,
            resolved_lp,
        );
        let productive = round_stats.applied_total > 0 && round_val.is_productive();
        if round_stats.applied_total > 0 {
            state.zero_rounds = 0;
            if productive || round_val.is_pruned() {
                state.stagnant_rounds = 0;
            } else {
                state.stagnant_rounds = state.stagnant_rounds.saturating_add(1);
            }
            if controller.state().cuts_active {
                let roi_work = round_stats
                    .sep_work
                    .saturating_add(round_stats.lp_resolve_work);
                let _ = controller.record_round_with_roi_work(
                    round_stats.applied_total,
                    round_stats.nnz_applied,
                    (round_stats.sep_work, roi_work),
                    post_lb.as_ref(),
                    req.incumbent_bound,
                    cancelled,
                );
            }
        } else {
            state.zero_rounds = state.zero_rounds.saturating_add(1);
        }

        let c_state = controller.state();
        state.family_zero_streak = c_state.family_zero_streak;
        state.family_applied = c_state.family_applied;
        state.family_dual_gain = c_state.family_dual_gain;
        state.last_round_applied = c_state.last_round_applied;

        let mut mean_eff_by_slot = [0.0_f64; cut::SeparatorSlot::ALL.len()];
        for idx in 0..cut::SeparatorSlot::ALL.len() {
            let applied = round_stats.applied_by_slot.get(idx).copied().unwrap_or(0);
            if applied > 0 {
                let eff_sum = round_stats
                    .efficacy_sum_by_slot
                    .get(idx)
                    .copied()
                    .unwrap_or(0.0);
                if let Some(dst) = mean_eff_by_slot.get_mut(idx) {
                    *dst = eff_sum / (applied as f64);
                }
            }
        }
        let productive_applied = if productive || round_val.is_pruned() {
            round_stats.applied_by_slot
        } else {
            [0; cut::SeparatorSlot::ALL.len()]
        };
        let tree_pol = tree_policy::TreeCutPolicy::from_policy(req.mip.cuts);
        self.family_tracker.observe_round(
            round_stats.ran_family_mask,
            round_stats.structural_skipped_mask,
            &productive_applied,
            &mean_eff_by_slot,
            &tree_pol,
        );
        if round_val.is_pruned() || (round_val.is_productive() && round_val.rel_gain > 0.0) {
            self.family_tracker.reset_structural_skips();
        }

        state.cuts_active = self.work_share_allows(req.mip.cuts);
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct NodeCutRoundStats {
    pub(super) applied_total: usize,
    pub(super) nnz_applied: usize,
    pub(super) sep_work: u64,
    pub(super) lp_resolve_work: u64,
    pub(super) applied_by_slot: [u64; cut::SeparatorSlot::ALL.len()],
    pub(super) efficacy_sum_by_slot: [f64; cut::SeparatorSlot::ALL.len()],
    pub(super) ran_family_mask: u32,
    pub(super) structural_skipped_mask: u32,
    pub(super) added_rows: usize,
    pub(super) added_nnz: usize,
}

pub(super) fn incumbent_domination_mode(
    ctx: &state::LevelContext,
) -> tree_policy::IncumbentDominationMode {
    if ctx.problems.problem.tie().entries().is_empty()
        && ctx.objective.position == objective::Position::Last
    {
        tree_policy::IncumbentDominationMode::EqualPermitted
    } else {
        tree_policy::IncumbentDominationMode::StrictOnly
    }
}

fn evaluate_tree_cut_round_value(
    ctx: &state::LevelContext,
    cuts_policy: policy::CutsPolicy,
    init_lb: Option<&number::Rational>,
    incumbent_bound: Option<&number::Rational>,
    domination_mode: tree_policy::IncumbentDominationMode,
    resolved_lp: Option<&session::LpOutcome>,
) -> (tree_policy::RoundValue, Option<number::Rational>) {
    let Some(outcome) = resolved_lp else {
        return (
            tree_policy::RoundValue {
                productivity: tree_policy::RoundProductivity::Stagnant,
                closure: tree_policy::RoundClosure::Open,
                rel_gain: 0.0,
            },
            None,
        );
    };
    let (kind, post_lb) = match outcome {
        session::LpOutcome::Infeasible { .. } => (tree_policy::RoundOutcomeKind::Infeasible, None),
        session::LpOutcome::Cutoff { safe_bound } => (
            tree_policy::RoundOutcomeKind::Cutoff,
            Some(ctx.objective.bound_from_safe(safe_bound.value())),
        ),
        session::LpOutcome::Optimal { safe_bound, .. } => (
            tree_policy::RoundOutcomeKind::Optimal,
            safe_bound.map(|sb| ctx.objective.bound_from_safe(sb.value())),
        ),
        session::LpOutcome::Unsolved { .. } => (tree_policy::RoundOutcomeKind::Unsolved, None),
    };
    let val = tree_policy::evaluate_round_value(
        init_lb,
        post_lb.as_ref(),
        kind,
        incumbent_bound,
        domination_mode,
        cuts_policy.tail_off_rel_ppm.get(),
    );

    (val, post_lb)
}

/// Bundled context for executing one tree-node separation and lazy-cut pass via [`run_node_cut_round`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct NodeCutRoundRequest<'a> {
    /// Immutable level context.
    pub ctx: &'a state::LevelContext,
    /// Active search node metadata.
    pub node: &'a store::StoredNode,
    /// Current LP relaxation primals.
    pub primals: &'a [f64],
    /// Active cuts policy governing round thresholds.
    pub cuts_policy: policy::CutsPolicy,
    /// Conservative integer LP cutoff applied on resolve.
    pub lp_cutoff: Option<i64>,
    /// Optional cooperative cancellation flag.
    pub cancel: Option<&'a AtomicBool>,
}

/// Output produced by [`run_node_cut_round`].
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct NodeCutRoundResult {
    /// Updated LP outcome if at least one cut triggered re-optimization.
    pub resolved_lp: Option<session::LpOutcome>,
    /// Newly emitted global cuts for barrier synchronization.
    pub emitted_cuts: Vec<cut::Cut>,
    /// Pool row references activated in the LP session.
    pub applied_cut_refs: Vec<row_origin::RowRef>,
    /// Count of accepted structural cuts applied during this round.
    pub cuts_applied_count: u64,
}

/// Executes one cutting-plane and fractional-lazy separation pass on `lp`, returning a resolved
/// LP outcome when any violated inequalities were appended.
pub fn run_node_cut_round(
    req: NodeCutRoundRequest<'_>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    cut_pool: &mut pool::CutPool,
    metrics_delta: &mut metrics::MetricsDelta,
    clock: &mut clock::DetClock,
) -> Result<NodeCutRoundResult, branch::BranchError> {
    let prob = &req.ctx.problems.problem;
    let initial_rows = prob.constraints().linear_count().max(1);
    let initial_nnz = req.ctx.problems.kernel_model.total_nnz().max(1);
    let mut controller = scheduler::CutLoopController::new(
        req.cuts_policy,
        scheduler::ContextMode::TreeNode {
            depth: req.node.tree.depth,
        },
        initial_rows,
        prob.columns().len().max(1),
        MIN_TREE_CUT_WORK_SUB_TICKS,
        None,
    )
    .with_lp_baseline(initial_rows, initial_nnz);
    if cut_pool.total_accepted() > 0 {
        controller.seed_from_pool_history(cut_pool.accepted_by_slot());
    }
    let budget = controller.next_round_budget();
    let mut runtime = NodeCutRoundRuntime {
        cut_pool,
        controller: &mut controller,
        budget,
        metrics_delta,
        clock,
        rc_raw_cutoff: None,
    };
    let (res, _, _) = run_node_cut_round_with_controller(req, trail, lp, &mut runtime)?;

    Ok(res)
}

pub(super) struct NodeCutRoundRuntime<'a> {
    pub(super) cut_pool: &'a mut pool::CutPool,
    pub(super) controller: &'a mut scheduler::CutLoopController,
    pub(super) budget: scheduler::RoundBudget,
    pub(super) metrics_delta: &'a mut metrics::MetricsDelta,
    pub(super) clock: &'a mut clock::DetClock,
    pub(super) rc_raw_cutoff: Option<number::Rational>,
}

pub(super) fn run_node_cut_round_with_controller(
    req: NodeCutRoundRequest<'_>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    rt: &mut NodeCutRoundRuntime<'_>,
) -> Result<
    (
        NodeCutRoundResult,
        NodeCutRoundStats,
        Option<basis::BasisState>,
    ),
    branch::BranchError,
> {
    let cut_pool = &mut *rt.cut_pool;
    let controller = &mut *rt.controller;
    let budget = rt.budget;
    let metrics_delta = &mut *rt.metrics_delta;
    let clock = &mut *rt.clock;
    let rc_raw_cutoff = rt.rc_raw_cutoff.as_ref();
    let mut out = NodeCutRoundResult::default();
    let mut stats = NodeCutRoundStats::default();
    let mut pre_cut_basis: Option<basis::BasisState> = None;
    let mut round_applied_any = false;
    let prob = &req.ctx.problems.problem;

    if !budget.exhausted() && !clock::CancelToken::flag_cancelled(req.cancel) {
        let sep_before = clock.spent_sub_ticks();
        let col_sides = eval::build_column_sides(prob, trail);
        let row_sides = eval::build_linear_row_sides(prob);
        let node_val = eval::node_validity(req.ctx, req.node);
        let scope = separate::SeparationScope::root(node_val, req.ctx.objective.active_level)
            .with_lineage(Some(&req.node.tree.lineage));

        let mut pool_scanned: u64 = 0;
        let active_entries: Vec<pool::PoolEntry> = cut_pool
            .active_iter()
            .filter(|entry| {
                pool_scanned = pool_scanned.saturating_add(1);
                structure::is_valid_at(
                    entry.cut.validity(),
                    req.ctx.objective.active_level,
                    Some(&req.node.tree.lineage),
                )
            })
            .cloned()
            .collect();
        let (_, _, dyn_total_slots) = lp.dynamic_cut_footprint();
        let active_dyn_rows = lp.active_dynamic_cut_rows();
        let dyn_rows_count = active_dyn_rows.len();
        let dyn_rows_nnz: usize = active_dyn_rows
            .iter()
            .map(|r| r.terms.len())
            .fold(0_usize, usize::saturating_add);
        stats.added_rows = dyn_rows_count;
        stats.added_nnz = dyn_rows_nnz;
        let initial_rows = prob.constraints().linear_count().max(1);
        let initial_nnz = req.ctx.problems.kernel_model.total_nnz().max(1);
        controller.set_density_baseline(
            initial_rows,
            initial_nnz,
            initial_rows.saturating_add(dyn_rows_count),
            initial_nnz.saturating_add(dyn_rows_nnz),
        );
        // The column and row sides built above, every pool entry tested for validity, each
        // active entry cloned with its terms, all dynamic cut slots, and active dynamic cut nnz.
        let cloned_terms = active_entries
            .iter()
            .map(|entry| u64::try_from(entry.cut.terms().len()).unwrap_or(u64::MAX))
            .fold(0_u64, u64::saturating_add);
        let setup_scanned = [
            u64::try_from(col_sides.len()).unwrap_or(u64::MAX),
            u64::try_from(row_sides.len()).unwrap_or(u64::MAX),
            pool_scanned,
            u64::try_from(active_entries.len()).unwrap_or(u64::MAX),
            cloned_terms,
            u64::try_from(dyn_total_slots).unwrap_or(u64::MAX),
            u64::try_from(dyn_rows_nnz).unwrap_or(u64::MAX),
        ]
        .into_iter()
        .fold(0_u64, u64::saturating_add);
        if setup_scanned > 0 {
            clock.record(clock::CounterFamily::Scan, setup_scanned);
        }
        let active_snaps: Vec<separate::ActiveCutSnapshot<'_>> = active_entries
            .iter()
            .map(|entry| {
                separate::ActiveCutSnapshot::new(
                    entry.row_ref,
                    Some(&entry.cut),
                    Some(entry.cut.proof()),
                    entry.cut.validity(),
                )
            })
            .collect();
        type CutSignature<'a> = (&'a [(column::Id, i64)], i64);

        let mut active_by_sig: BTreeMap<CutSignature<'_>, usize> = BTreeMap::new();
        for (idx, entry) in active_entries.iter().enumerate() {
            active_by_sig
                .entry((entry.cut.terms(), entry.cut.upper()))
                .or_insert(idx);
        }
        let mapping_rows: Vec<(basis::DynamicRowId, separate::ActiveCutSnapshot<'_>)> =
            active_dyn_rows
                .into_iter()
                .filter_map(|row| {
                    let domain::Range::AtMost(upper) = row.range else {
                        return None;
                    };
                    let idx = *active_by_sig.get(&(row.terms, upper))?;
                    let entry = active_entries.get(idx)?;
                    Some((
                        row.row_id,
                        separate::ActiveCutSnapshot::new(
                            entry.row_ref,
                            Some(&entry.cut),
                            Some(entry.cut.proof()),
                            entry.cut.validity(),
                        ),
                    ))
                })
                .collect();
        let mapping = gomory::TableauRowMapping::new(mapping_rows);

        let setup_delta = clock.spent_sub_ticks().saturating_sub(sep_before);
        let hard_nnz_cap = pool_select::active_cut_nnz_hard_cap(initial_nnz);
        let hard_headroom = hard_nnz_cap.saturating_sub(dyn_rows_nnz);
        let pass_nnz_cap = budget.nnz_remaining.min(hard_headroom);
        let mut round_budget = budget;
        round_budget.work_remaining = round_budget.work_remaining.saturating_sub(setup_delta);
        round_budget.nnz_remaining = pass_nnz_cap;

        let cut_settings = settings::CutSettings::from_policy(req.cuts_policy);
        let round_input = round::CutRoundInput::new(
            separate::ModelContext::new(prob, &req.ctx.problems.structure),
            separate::RelaxationState::new(&col_sides, &row_sides, req.primals),
            scope,
            round_budget,
            cut_settings,
        )
        .with_certified(policy::CertifiedMode::Off)
        .with_lp_footprint(initial_nnz, dyn_rows_nnz);

        let round_out = round::CutRound::new(req.cuts_policy).run_with_controller(
            round_input,
            &active_snaps,
            Some(round::TableauInput {
                session: lp,
                mapping: &mapping,
            }),
            cut_pool,
            controller,
            clock,
        );
        let sep_delta = clock.spent_sub_ticks().saturating_sub(sep_before);
        metrics_delta.add_phase_sub_ticks(metrics::Phase::TreeCuts, sep_delta);
        stats.sep_work = sep_delta;
        stats.structural_skipped_mask = round_out.structural_skipped_mask;

        for &slot in round_out.generated_by_family.keys() {
            stats.ran_family_mask |= 1_u32 << slot.bit();
        }

        let hit_entries: Vec<(row_origin::RowRef, cut::Cut)> = round_out
            .pool_hits
            .iter()
            .filter_map(|sref| {
                cut_pool
                    .entry(sref.row_ref)
                    .map(|entry| (sref.row_ref, entry.cut.clone()))
            })
            .collect();
        enum TreeBatchCut<'a> {
            Hit {
                rref: row_origin::RowRef,
                cut_ref: &'a cut::Cut,
            },
            New {
                rref: row_origin::RowRef,
                cut_ref: &'a cut::Cut,
            },
        }
        let mut batch_meta =
            Vec::with_capacity(hit_entries.len().saturating_add(round_out.accepted.len()));
        let mut batch_rows =
            Vec::with_capacity(hit_entries.len().saturating_add(round_out.accepted.len()));
        let mut batch_nnz_added = 0_usize;
        for (rref, hit_cut) in &hit_entries {
            let nnz = hit_cut.support();
            if batch_nnz_added.saturating_add(nnz) > pass_nnz_cap {
                continue;
            }
            batch_nnz_added = batch_nnz_added.saturating_add(nnz);
            batch_meta.push(TreeBatchCut::Hit {
                rref: *rref,
                cut_ref: hit_cut,
            });
            batch_rows.push((hit_cut.terms(), domain::Range::AtMost(hit_cut.upper())));
        }
        for (sref, acut) in round_out.pool_refs.iter().zip(round_out.accepted.iter()) {
            let nnz = acut.support();
            if batch_nnz_added.saturating_add(nnz) > pass_nnz_cap {
                continue;
            }
            batch_nnz_added = batch_nnz_added.saturating_add(nnz);
            batch_meta.push(TreeBatchCut::New {
                rref: sref.row_ref,
                cut_ref: acut,
            });
            batch_rows.push((acut.terms(), domain::Range::AtMost(acut.upper())));
        }

        let mut newly_applied = 0_u64;
        if !batch_rows.is_empty() && !clock::CancelToken::flag_cancelled(req.cancel) {
            if pre_cut_basis.is_none() {
                pre_cut_basis = Some(lp.capture_basis(basis::CaptureWeights::Include));
            }
            let appended = match lp.append_integer_rows(&batch_rows) {
                Ok(ids) => ids,
                Err(session::SessionError::CutRejected) => vec![None; batch_rows.len()],
                Err(err) => return Err(branch::BranchError::Session(err)),
            };
            for (maybe_id, item) in appended.into_iter().zip(batch_meta) {
                let Some(row_id) = maybe_id else {
                    continue;
                };
                let (rref, cut_ref, is_new) = match item {
                    TreeBatchCut::Hit { rref, cut_ref } => (rref, cut_ref, false),
                    TreeBatchCut::New { rref, cut_ref } => (rref, cut_ref, true),
                };
                lp.set_dynamic_cut_ref(row_id, rref);
                cut_pool.mark_active(rref);
                out.applied_cut_refs.push(rref);
                round_applied_any = true;
                stats.applied_total = stats.applied_total.saturating_add(1);
                stats.nnz_applied = stats.nnz_applied.saturating_add(cut_ref.support());
                let slot_idx = cut_ref.slot().bit() as usize;
                if let Some(dst) = stats.applied_by_slot.get_mut(slot_idx) {
                    *dst = dst.saturating_add(1);
                }
                let eff = cut_ref.efficacy(req.primals);
                if eff.is_finite()
                    && eff >= 0.0
                    && let Some(dst_eff) = stats.efficacy_sum_by_slot.get_mut(slot_idx)
                {
                    *dst_eff += eff;
                }
                if is_new {
                    newly_applied = newly_applied.saturating_add(1);
                    if cut_ref.validity().region() == validity::Region::Global {
                        out.emitted_cuts.push(cut_ref.clone());
                    }
                }
            }
        }
        out.cuts_applied_count = newly_applied;
    }

    if candidate_lazy::LazyEvaluator::has_fractional_families(&req.ctx.problems.original_problem) {
        let relaxed_orig = req
            .ctx
            .problems
            .postsolve
            .uncrush_relaxed(&space::Relaxed::new(req.primals.to_vec()))
            .unwrap_or_else(|_| space::Relaxed::new(req.primals.to_vec()));
        let sep_lazy = candidate_lazy::LazyEvaluator::separate_fractional(
            &req.ctx.problems.original_problem,
            &relaxed_orig,
            clock,
        );
        if !sep_lazy.rows.is_empty() {
            if pre_cut_basis.is_none() {
                pre_cut_basis = Some(lp.capture_basis(basis::CaptureWeights::Include));
            }
            match candidate_lazy::apply_lazy_rows_to_lp(
                &sep_lazy.rows,
                req.ctx,
                cut_pool,
                lp,
                req.node.tree.generation,
                clock,
            )? {
                candidate_lazy::LazyCutApplyOutcome::ProvedInfeasible => {
                    out.resolved_lp = Some(session::LpOutcome::Infeasible {
                        verified: true,
                        margin: value::Value::from_i128(1),
                    });
                    return Ok((out, stats, pre_cut_basis));
                }
                candidate_lazy::LazyCutApplyOutcome::Applied {
                    applied_refs,
                    newly_minted_cuts,
                    ..
                } => {
                    if !applied_refs.is_empty() {
                        round_applied_any = true;
                        stats.applied_total =
                            stats.applied_total.saturating_add(applied_refs.len());
                    }
                    out.applied_cut_refs.extend(applied_refs);
                    out.emitted_cuts.extend(newly_minted_cuts);
                }
            }
        }
    }

    if round_applied_any {
        if clock.is_frame_expired() || clock.frame_budget_remaining_sub_ticks() == Some(0) {
            out.resolved_lp = Some(session::LpOutcome::Unsolved {
                cause: simplex_solve::Cause::Budget,
                bound: None,
            });
            return Ok((out, stats, pre_cut_basis));
        }
        let lp_pol = lp.policy();
        let remaining_frame = clock.frame_budget_remaining_sub_ticks();
        let lp_work = remaining_frame.map_or(lp_pol.node_work_cap, |rem| {
            policy::DetBudget::from_sub_ticks(lp_pol.node_work_cap.sub_ticks().min(rem))
        });
        let lp_req = session::LpRequest::from_policy(&lp_pol)
            .with_budget(lp_pol.max_node_pivots, lp_work)
            .with_cutoff(req.lp_cutoff)
            .with_reduced_costs(if rc_raw_cutoff.is_some() {
                policy::Switch::On
            } else {
                policy::Switch::Off
            });
        let lp_before = clock.spent_sub_ticks();
        let next_outcome = if let Some(rem) = remaining_frame {
            let mut lp_frame = clock.push_frame_sub_ticks(rem);
            let res = lp
                .solve_with_rc_cutoff(lp_req, rc_raw_cutoff, req.cancel, lp_frame.clock_mut())
                .map_err(branch::BranchError::Session)?;
            let _ = lp_frame.finish();
            res
        } else {
            lp.solve_with_rc_cutoff(lp_req, rc_raw_cutoff, req.cancel, clock)
                .map_err(branch::BranchError::Session)?
        };
        let lp_delta = clock.spent_sub_ticks().saturating_sub(lp_before);
        metrics_delta.lp_solves = metrics_delta.lp_solves.saturating_add(1);
        metrics_delta.simplex_pivots = metrics_delta
            .simplex_pivots
            .saturating_add(lp.last_solve_pivots());
        metrics_delta.add_phase_sub_ticks(metrics::Phase::NodeLp, lp_delta);
        metrics_delta.node_lp_sub_ticks = metrics_delta.node_lp_sub_ticks.saturating_add(lp_delta);
        stats.lp_resolve_work = lp_delta;
        out.resolved_lp = Some(next_outcome);
    }

    Ok((out, stats, pre_cut_basis))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{builder, constraint, objective};
    use milp_core::space::node as space_node;
    use milp_core::{clock, domain};
    use milp_cuts::cuts::{pool, scheduler};
    use milp_model::kernel::metrics;
    use milp_model::kernel::{cut, cut_proof};
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    use crate::branch::{eval, state, store, trail, tree_cuts};

    #[test]
    fn active_vs_dormant_pool_work_scales_with_active_not_total_pool() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        let r0 = mb
            .add_linear_domain(
                vec![(x0, 2), (x1, 2)],
                domain::Range::AtLeast(3),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let tr = trail::BranchTrail::from_problem(&ctx.problems.problem).expect("trail");

        let proof = cut_proof::CutProof::combined(
            prob.validity(),
            cut_proof::CombinedProof::new(
                vec![(
                    cut_proof::RowPremise::problem(r0, domain::Side::Lower, 1, 3),
                    1,
                )],
                Vec::new(),
                1,
                cut_proof::RoundMode::Exact,
            ),
        );

        let mut scan_ops_by_size = Vec::new();
        let mut tree_ticks_by_size = Vec::new();

        for dormant_count in [100_usize, 1_000, 10_000] {
            let mut lp =
                session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).expect("lp");
            let mut cpool = pool::CutPool::with_capacity(12_000);

            // Insert 10 ActiveInLp cuts.
            for k in 0..10_i64 {
                let c = cut::Cut::new(
                    cut::SeparatorSlot::Mir,
                    vec![(x0, k + 1), (x1, k + 2)],
                    2 * k + 3,
                    proof.clone(),
                )
                .expect("active");
                let sref = cpool.insert(c).expect("ins_active");
                cpool.mark_active(sref.row_ref);
            }
            // Insert `dormant_count` Dormant cuts (valid, non-violated at [0.5, 1.0]).
            for k in 0..dormant_count {
                let c_coeff = i64::try_from(k).unwrap_or(0).saturating_add(100);
                let c = cut::Cut::new(
                    cut::SeparatorSlot::Knapsack,
                    vec![(x0, c_coeff), (x1, 1)],
                    c_coeff.saturating_add(10),
                    proof.clone(),
                )
                .expect("dormant");
                let _ = cpool.insert(c).expect("ins_dormant");
            }
            assert_eq!(cpool.active_len(), 10);
            assert_eq!(cpool.dormant_len(), dormant_count);

            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let mut md = metrics::MetricsDelta::default();
            let mut controller = tree_cuts::TreeCutController::default();
            let mut sched = scheduler::CutSchedulerState::new(mip.cuts.strategy);
            let mut node = store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
            node.tree.depth = 1;

            let _ = eval::solve_relaxation_with_tree_cuts(
                eval::RelaxSolveRequest {
                    ctx: &ctx,
                    node: &node,
                    mip,
                    tree_cuts_enabled: policy::Switch::On,
                    incumbent_bound: None,
                    lp_cutoff: None,
                    cancel: None,
                },
                &tr,
                &mut lp,
                eval::RelaxSolveTargets {
                    cut_pool: Some(&mut cpool),
                    metrics: &mut md,
                    emitted_cuts: &mut Vec::new(),
                    applied_cut_refs: &mut Vec::new(),
                },
                &mut controller,
                &mut sched,
                &mut clk,
            )
            .expect("solve");

            let tree_sub = md
                .phase_sub_ticks
                .get(metrics::Phase::TreeCuts.index())
                .copied()
                .unwrap_or(0);
            let scan_ops = clk.stats().get(clock::CounterFamily::Scan);
            tree_ticks_by_size.push(tree_sub);
            scan_ops_by_size.push(scan_ops);
        }

        let scan_100 = scan_ops_by_size.first().copied().unwrap_or(0);
        let scan_1k = scan_ops_by_size.get(1).copied().unwrap_or(0);
        let scan_10k = scan_ops_by_size.get(2).copied().unwrap_or(0);
        let ticks_1k = tree_ticks_by_size.get(1).copied().unwrap_or(0);
        let ticks_10k = tree_ticks_by_size.get(2).copied().unwrap_or(0);

        assert!(scan_100 > 0);
        assert!(
            scan_10k < 2_000,
            "10k dormant pool must use bounded probe instead of scanning 10k entries: scan_10k={scan_10k}"
        );
        assert_eq!(
            scan_1k, scan_10k,
            "bounded dormant scan ops must stay invariant between 1k and 10k dormant entries"
        );
        assert!(
            ticks_10k <= ticks_1k.saturating_mul(2).max(1),
            "TreeCuts DetClock work must scale with active+bounded_probe, not total pool (1k={ticks_1k}, 10k={ticks_10k})"
        );
    }

    #[test]
    fn node_pass_nnz_cap_bounds_single_pass_dynamic_cut_additions() {
        let mut mb = builder::Builder::new();
        let n_cols = 900_usize;
        let mut vars = Vec::with_capacity(n_cols);
        for _ in 0..n_cols {
            vars.push(mb.add_binary().expect("x"));
        }
        let r0 = mb
            .add_linear_domain(
                vars.iter().take(4).map(|&c| (c, 2_i64)).collect(),
                domain::Range::AtLeast(3),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        mb.add_level(
            objective::Sense::Minimize,
            vars.iter().take(4).map(|&c| (c, 1_i64)),
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let tr = trail::BranchTrail::from_problem(&ctx.problems.problem).expect("trail");
        let mut lp =
            session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).expect("lp");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let session::LpOutcome::Optimal { primal, .. } = lp
            .solve(
                session::LpRequest::from_policy(&mip.lp_bridge),
                None,
                &mut clk,
            )
            .expect("solve")
        else {
            panic!("expected optimal");
        };

        let proof = cut_proof::CutProof::combined(
            prob.validity(),
            cut_proof::CombinedProof::new(
                vec![(
                    cut_proof::RowPremise::problem(r0, domain::Side::Lower, 1, 3),
                    1,
                )],
                Vec::new(),
                1,
                cut_proof::RoundMode::Exact,
            ),
        );
        // Three 900-NNZ cuts (total 2_700 NNZ > NODE_PASS_NNZ_CAP = 2_000), all violated at primal.
        let mut cpool = pool::CutPool::with_capacity(16);
        for offset in 0..3_i64 {
            let terms: Vec<(milp_core::problem::column::Id, i64)> = vars
                .iter()
                .enumerate()
                .map(|(idx, &c)| (c, if idx == 0 { 10 + offset } else { 1 }))
                .collect();
            let c = cut::Cut::new(cut::SeparatorSlot::Mir, terms, 1, proof.clone()).expect("cut");
            let _ = cpool.insert(c).expect("ins");
        }
        assert_eq!(cpool.dormant_len(), 3);

        let mut node = store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
        node.tree.depth = 1;
        let mut cuts_policy = mip.cuts;
        cuts_policy.family_bits = 1_u32 << cut::SeparatorSlot::Mir.bit();
        cuts_policy.budget_nnz_mult = policy::PositiveCount::const_new(2);
        let expected_nnz_cap = (prob.constraints().linear_count().max(1) + prob.columns().len())
            .saturating_mul(cuts_policy.budget_nnz_mult.get() as usize);
        let mut md = metrics::MetricsDelta::default();
        let res = tree_cuts::run_node_cut_round(
            tree_cuts::NodeCutRoundRequest {
                ctx: &ctx,
                node: &node,
                primals: &primal,
                cuts_policy,
                lp_cutoff: None,
                cancel: None,
            },
            &tr,
            &mut lp,
            &mut cpool,
            &mut md,
            &mut clk,
        )
        .expect("round");
        assert_eq!(res.applied_cut_refs.len(), 2);
        assert_eq!(cpool.active_len(), 2);
        assert!(cpool.dormant_len() >= 1);
        let (_, dyn_nnz, _) = lp.dynamic_cut_footprint();
        assert!(
            dyn_nnz <= expected_nnz_cap,
            "single pass added {dyn_nnz} NNZ > cap {expected_nnz_cap}"
        );
    }
}
