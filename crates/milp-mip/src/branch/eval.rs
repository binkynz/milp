//! Search-node evaluation utilities handling exact dual-bound domination, lazy inequality
//! conversion into canonical [`crate::cuts::cut::Cut`] entries, candidate extraction, and chunk tracking.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use milp_core::problem::{self, column, constraint, objective};
use milp_core::space::{self, lazy, validity};
use milp_core::{clock, domain, row_origin};
use milp_exact::{number, value};
use milp_simplex::solve as simplex_solve;

use crate::branch::{self, candidate, candidate_lazy, spawn, state, store, trail};
use crate::cuts::{cut, exact, gomory, pool, round, scheduler, separate, settings, tree_policy};
use crate::kernel::{metrics, model, regime, structure};
use crate::lp_bridge::{basis, completion, session};
use crate::policy;

const MIN_TREE_CUT_WORK_SUB_TICKS: u64 = clock::DetClock::work_units_to_sub_ticks(16_384);
const DUAL_POLISH_GAP_INV_TOL: i128 = 10_000_000;

/// Persistent cross-node tree cutting-plane ROI, work-share, bound-proximity, and per-family
/// adaptive backoff controller owned per worker.
#[derive(Clone, Debug, Default)]
pub(crate) struct TreeCutController {
    cum_tree_cuts_sub: u64,
    cum_node_lp_sub: u64,
    family_tracker: tree_policy::TreeFamilyTracker,
    nodes_observed: u64,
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

    fn observe_node_bound(&mut self, node_lb: Option<&number::Rational>) {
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

    fn update_lp_footprint(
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

    fn record_tree_cut_scan_work(&mut self, scan_sub: u64) {
        self.cum_tree_cuts_sub = self.cum_tree_cuts_sub.saturating_add(scan_sub);
    }

    fn lp_size_snapshot(&self) -> Option<tree_policy::LpSizeSnapshot> {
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

    fn refresh_density_decision(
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

    fn evaluate_node(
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
    fn can_separate_node(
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

    fn build_node_controller(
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

    fn node_round_budget(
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

    fn record_round_outcome(
        &mut self,
        req: RelaxSolveRequest<'_>,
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
struct NodeCutRoundStats {
    applied_total: usize,
    nnz_applied: usize,
    sep_work: u64,
    lp_resolve_work: u64,
    applied_by_slot: [u64; cut::SeparatorSlot::ALL.len()],
    efficacy_sum_by_slot: [f64; cut::SeparatorSlot::ALL.len()],
    ran_family_mask: u32,
    structural_skipped_mask: u32,
    added_rows: usize,
    added_nnz: usize,
}

fn incumbent_domination_mode(ctx: &state::LevelContext) -> tree_policy::IncumbentDominationMode {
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

/// Checks whether a verified dual lower bound `node_lb` is dominated by `incumbent_bound`.
#[must_use]
pub fn is_bound_dominated(
    prob: &problem::Problem,
    position: objective::Position,
    node_lb: Option<&number::Rational>,
    incumbent_bound: Option<&number::Rational>,
) -> bool {
    let (Some(lb), Some(inc)) = (node_lb, incumbent_bound) else {
        return false;
    };
    if lb > inc {
        return true;
    }

    lb == inc && prob.tie().entries().is_empty() && position == objective::Position::Last
}

/// Computes node validity scope given `ctx` and `node` (`Global` at root, `Below(node.id)` below).
#[must_use]
pub fn node_validity(ctx: &state::LevelContext, node: &store::StoredNode) -> validity::Validity {
    if node.tree.depth == 0 {
        ctx.objective.base_validity
    } else {
        ctx.objective
            .base_validity
            .join(validity::Validity::below(node.id))
            .unwrap_or_else(|| validity::Validity::below(node.id))
    }
}

/// Returns total LP primal integrality gap scaled in parts-per-million (`0` when integral).
#[must_use]
pub fn compute_fractionality_ppm(prob: &problem::Problem, primals: &[f64]) -> u64 {
    let mut sum_frac = 0.0_f64;
    for (col_id, col_def) in prob.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(&val) = primals.get(col_id.slot()) else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        let frac = (val - val.round()).abs();
        if frac > branch::INTEGRALITY_EPS {
            sum_frac += frac;
        }
    }
    let scaled = (sum_frac * 1_000_000.0).min((u64::MAX / 4) as f64);

    #[expect(
        clippy::cast_possible_truncation,
        reason = "scaled >= 0.0 is explicitly clamped below u64::MAX / 4"
    )]
    {
        scaled.round() as u64
    }
}

/// Borrowed dense slot-indexed conflict and inference scores for fractional candidate scoring.
pub(crate) struct DenseCandidateScores<'a> {
    pub(crate) conflict_scores: &'a [f64],
    pub(crate) conflict_max: f64,
    pub(crate) inference_gains: &'a [u64],
}

/// Extracts fractional integer branching candidates from relaxation `primals` and active `trail`.
#[must_use]
pub fn collect_fractional_candidates(
    prob: &problem::Problem,
    branch_trail: &trail::BranchTrail,
    primals: &[f64],
    conflict_scores: &BTreeMap<column::Id, f64>,
    inference_gains: &BTreeMap<column::Id, u64>,
) -> Vec<branch::BranchCandidate> {
    let conflict_max = conflict_scores
        .values()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(0.0_f64, f64::max);

    collect_fractional_candidates_with(
        prob,
        branch_trail,
        primals,
        |col_id| {
            if conflict_max > 0.0 {
                conflict_scores
                    .get(&col_id)
                    .filter(|s| s.is_finite() && **s > 0.0)
                    .map_or(0, |s| {
                        float_score_to_ppm((*s / conflict_max).clamp(0.0, 1.0))
                    })
            } else {
                0
            }
        },
        |col_id| inference_gains.get(&col_id).copied().unwrap_or(0),
    )
}

/// Extracts fractional integer branching candidates using dense slot-indexed conflict scores
/// and precomputed `conflict_max` / dense inference gains (`&[]` when populated later).
pub(crate) fn collect_fractional_candidates_dense(
    prob: &problem::Problem,
    branch_trail: &trail::BranchTrail,
    primals: &[f64],
    conflict_scores: &[f64],
    conflict_max: f64,
    inference_gains: &[u64],
) -> Vec<branch::BranchCandidate> {
    let scores = DenseCandidateScores {
        conflict_scores,
        conflict_max,
        inference_gains,
    };
    collect_fractional_candidates_with(
        prob,
        branch_trail,
        primals,
        |col_id| dense_conflict_ppm(scores.conflict_scores, scores.conflict_max, col_id),
        |col_id| {
            scores
                .inference_gains
                .get(col_id.slot())
                .copied()
                .unwrap_or(0)
        },
    )
}

/// Extracts fractional integer branching candidates over `basic_cols` and sorts into canonical
/// column order (`<= O(m)` instead of `O(n)`).
pub(crate) fn collect_fractional_candidates_basic_dense(
    prob: &problem::Problem,
    branch_trail: &trail::BranchTrail,
    primals: &[f64],
    scores: DenseCandidateScores<'_>,
    basic_cols: impl Iterator<Item = column::Id>,
) -> Vec<branch::BranchCandidate> {
    let priorities = prob.priorities();
    let conflict_ppm_fn =
        |col_id| dense_conflict_ppm(scores.conflict_scores, scores.conflict_max, col_id);
    let infer_ppm_fn = |col_id: column::Id| {
        scores
            .inference_gains
            .get(col_id.slot())
            .copied()
            .unwrap_or(0)
    };
    let mut out = Vec::new();

    for col_id in basic_cols {
        if let Some(col_def) = prob.columns().get(col_id)
            && let Some(cand) = build_fractional_candidate(
                col_id,
                col_def,
                (branch_trail, primals, priorities),
                &conflict_ppm_fn,
                &infer_ppm_fn,
            )
        {
            out.push(cand);
        }
    }
    out.sort_unstable_by_key(|c| c.col);
    out
}

/// Returns `true` if any unfixed integer column in `cols` has a fractional primal value.
pub(crate) fn has_fractional_integer_in(
    prob: &problem::Problem,
    branch_trail: &trail::BranchTrail,
    primals: &[f64],
    cols: impl Iterator<Item = column::Id>,
) -> bool {
    cols.into_iter().any(|col_id| {
        prob.columns().get(col_id).is_some_and(|col_def| {
            is_column_fractional(col_id, col_def, branch_trail, primals).is_some()
        })
    })
}

fn dense_conflict_ppm(conflict_scores: &[f64], conflict_max: f64, col_id: column::Id) -> u64 {
    if conflict_max > 0.0 {
        conflict_scores
            .get(col_id.slot())
            .copied()
            .filter(|s| s.is_finite() && *s > 0.0)
            .map_or(0, |s| {
                float_score_to_ppm((s / conflict_max).clamp(0.0, 1.0))
            })
    } else {
        0
    }
}

fn is_column_fractional(
    col_id: column::Id,
    col_def: &column::Column,
    branch_trail: &trail::BranchTrail,
    primals: &[f64],
) -> Option<(domain::Bounds, f64)> {
    if col_def.integrality() != column::Integrality::Integer {
        return None;
    }
    let bounds = branch_trail.bounds(col_id)?;
    if bounds.is_fixed() {
        return None;
    }
    let &lp_val = primals.get(col_id.slot())?;
    if !lp_val.is_finite() {
        return None;
    }
    let frac = (lp_val - lp_val.round()).abs();
    (frac > branch::INTEGRALITY_EPS).then_some((bounds, lp_val))
}

fn build_fractional_candidate<F, G>(
    col_id: column::Id,
    col_def: &column::Column,
    (branch_trail, primals, priorities): (
        &trail::BranchTrail,
        &[f64],
        &problem::metadata::PriorityOrder,
    ),
    conflict_ppm_fn: &F,
    infer_ppm_fn: &G,
) -> Option<branch::BranchCandidate>
where
    F: Fn(column::Id) -> u64,
    G: Fn(column::Id) -> u64,
{
    let (bounds, lp_val) = is_column_fractional(col_id, col_def, branch_trail, primals)?;
    let p_class = priorities
        .class(col_id)
        .unwrap_or_else(|| problem::metadata::PriorityClass::new(u32::MAX / 2));

    Some(branch::BranchCandidate {
        col: col_id,
        lp_value: lp_val,
        current_bounds: bounds,
        conflict_score_ppm: conflict_ppm_fn(col_id),
        inference_gain_ppm: infer_ppm_fn(col_id),
        priority_class: p_class,
    })
}

fn collect_fractional_candidates_with<F, G>(
    prob: &problem::Problem,
    branch_trail: &trail::BranchTrail,
    primals: &[f64],
    conflict_ppm_fn: F,
    infer_ppm_fn: G,
) -> Vec<branch::BranchCandidate>
where
    F: Fn(column::Id) -> u64,
    G: Fn(column::Id) -> u64,
{
    let priorities = prob.priorities();
    let mut out = Vec::new();

    for (col_id, col_def) in prob.columns().iter() {
        if let Some(cand) = build_fractional_candidate(
            col_id,
            col_def,
            (branch_trail, primals, priorities),
            &conflict_ppm_fn,
            &infer_ppm_fn,
        ) {
            out.push(cand);
        }
    }

    out
}

/// Builds a [`scheduler::WorkerRoundSummary`] recording cuts, nonzeros, and work after a cut round.
#[must_use]
pub const fn build_worker_round_summary(
    cuts_applied: usize,
    nnz_applied: usize,
    work_spent: u64,
    rounds_completed: u32,
) -> scheduler::WorkerRoundSummary {
    scheduler::WorkerRoundSummary::new(cuts_applied, nnz_applied, work_spent, rounds_completed)
}

/// Request parameters governing [`polish_optimal_dual_bound`].
pub(crate) struct DualPolishRequest<'a> {
    pub(crate) ctx: &'a state::LevelContext,
    pub(crate) certified: policy::CertifiedMode,
    pub(crate) incumbent: Option<&'a number::Rational>,
    pub(crate) raw_lp_bound: Option<&'a number::Rational>,
    pub(crate) current_lb: Option<&'a number::Rational>,
    pub(crate) cancel: Option<&'a AtomicBool>,
}

/// Outcome of an exact dual basis polish attempt on an optimal LP relaxation.
pub(crate) struct DualPolishOutcome {
    pub(crate) polished_lb: Option<number::Rational>,
    pub(crate) spent_sub_ticks: u64,
}

impl DualPolishOutcome {
    /// Raises `node_lb` monotonically when polishing produced a tighter valid bound.
    pub(crate) fn apply_monotone(&self, node_lb: &mut Option<number::Rational>) {
        if let Some(lb) = &self.polished_lb
            && node_lb.as_ref().is_none_or(|cur| lb > cur)
        {
            *node_lb = Some(lb.clone());
        }
    }
}

/// Returns `true` when `!Vipr`, `incumbent` exists, and `0 < inc - node_lb <= 1e-7 * max(1, |inc|)`.
#[must_use]
pub(crate) fn should_polish_dual_bound(
    certified: policy::CertifiedMode,
    incumbent: Option<&number::Rational>,
    node_lb: Option<&number::Rational>,
) -> bool {
    if matches!(certified, policy::CertifiedMode::Vipr) {
        return false;
    }
    let (Some(inc), Some(lb)) = (incumbent, node_lb) else {
        return false;
    };
    let gap = inc.clone() - lb;
    if !gap.is_positive() {
        return false;
    }
    let scale = inc.abs().max(number::Rational::one());

    (gap * number::Rational::from(DUAL_POLISH_GAP_INV_TOL)) <= scale
}

/// Runs [`session::LpSession::exact_dual_polish`] when [`should_polish_dual_bound`] holds and
/// lifts any recovered raw bound via `req.ctx.objective`.
pub(crate) fn polish_optimal_dual_bound(
    lp: &mut session::LpSession,
    req: DualPolishRequest<'_>,
    clock: &mut clock::DetClock,
) -> DualPolishOutcome {
    let _ = req.raw_lp_bound;
    if !should_polish_dual_bound(req.certified, req.incumbent, req.current_lb) {
        return DualPolishOutcome {
            polished_lb: None,
            spent_sub_ticks: 0,
        };
    }
    let before = clock.spent_sub_ticks();
    let polished_raw = lp.exact_dual_polish(
        &req.ctx.problems.kernel_model,
        lp.policy().node_work_cap,
        clock,
        req.cancel,
    );
    let spent_sub_ticks = clock.spent_sub_ticks().saturating_sub(before);
    let polished_lb = polished_raw
        .as_ref()
        .map(|raw| req.ctx.objective.snap_rational_to_lattice(raw));

    DualPolishOutcome {
        polished_lb,
        spent_sub_ticks,
    }
}

/// Evaluates whether a candidate rejection closes an integral relaxation leaf permanently.
#[must_use]
pub fn is_exact_integral_rejection(
    certified: policy::CertifiedMode,
    rejection: Option<&candidate::RejectionReason>,
) -> bool {
    let exact_rejected = matches!(
        rejection,
        Some(
            candidate::RejectionReason::Completion(completion::CompletionStatus::Infeasible)
                | candidate::RejectionReason::ProblemViolation(_)
                | candidate::RejectionReason::Cutoff
                | candidate::RejectionReason::HeldLevelViolated { .. }
                | candidate::RejectionReason::LazyViolated { .. }
        )
    );
    exact_rejected
        && (!matches!(certified, policy::CertifiedMode::Vipr)
            || matches!(
                rejection,
                Some(
                    candidate::RejectionReason::Completion(
                        completion::CompletionStatus::Infeasible
                    ) | candidate::RejectionReason::Cutoff
                        | candidate::RejectionReason::ProblemViolation(_)
                )
            ))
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

struct NodeCutRoundRuntime<'a> {
    cut_pool: &'a mut pool::CutPool,
    controller: &'a mut scheduler::CutLoopController,
    budget: scheduler::RoundBudget,
    metrics_delta: &'a mut metrics::MetricsDelta,
    clock: &'a mut clock::DetClock,
    rc_raw_cutoff: Option<number::Rational>,
}

fn run_node_cut_round_with_controller(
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
        let col_sides = build_column_sides(prob, trail);
        let row_sides = build_linear_row_sides(prob);
        let node_val = node_validity(req.ctx, req.node);
        let scope = separate::SeparationScope::root(node_val, req.ctx.objective.active_level)
            .with_lineage(Some(&req.node.tree.lineage));

        let mut pool_scanned: u64 = 0;
        let active_entries: Vec<pool::PoolEntry> = cut_pool
            .iter()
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
        let mut round_budget = budget;
        round_budget.work_remaining = round_budget.work_remaining.saturating_sub(setup_delta);

        let cut_settings = settings::CutSettings::from_policy(req.cuts_policy);
        let round_input = round::CutRoundInput::new(
            separate::ModelContext::new(prob, &req.ctx.problems.structure),
            separate::RelaxationState::new(&col_sides, &row_sides, req.primals),
            scope,
            round_budget,
            cut_settings,
        )
        .with_certified(policy::CertifiedMode::Off);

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
        for (rref, hit_cut) in &hit_entries {
            batch_meta.push(TreeBatchCut::Hit {
                rref: *rref,
                cut_ref: hit_cut,
            });
            batch_rows.push((hit_cut.terms(), domain::Range::AtMost(hit_cut.upper())));
        }
        for (sref, acut) in round_out.pool_refs.iter().zip(round_out.accepted.iter()) {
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
        let lp_work = match remaining_frame {
            Some(rem) => {
                policy::DetBudget::from_sub_ticks(lp_pol.node_work_cap.sub_ticks().min(rem))
            }
            None => lp_pol.node_work_cap,
        };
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

/// Whether a closed integral leaf carries a confirmed dual lower bound (or a fixed-singleton box).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LeafClosureProof {
    /// A safe dual bound was established for this node, or its column box is a fixed singleton.
    #[default]
    Proven,
    /// Feasibility of the integral incumbent was verified, but no safe dual bound could be confirmed
    /// for this node's relaxation (for example due to a 2^53 steering stand-in).
    Unproved,
}

impl LeafClosureProof {
    /// Merges two leaf closure proofs conservatively: `Unproved` dominates `Proven`.
    #[must_use]
    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Proven, Self::Proven) => Self::Proven,
            (Self::Unproved, _) | (_, Self::Unproved) => Self::Unproved,
        }
    }
}

/// Request parameters for evaluating an LP-integral relaxation point inside a worker step.
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct IntegralNodeRequest<'a> {
    /// Active level context and coordinate maps.
    pub ctx: &'a state::LevelContext,
    /// Active node record.
    pub node: &'a store::StoredNode,
    /// LP bridge policy governing exact completion.
    pub lp_policy: policy::LpBridgePolicy,
    /// Active verified incumbent objective bound at the active level.
    pub incumbent_bound: Option<&'a number::Rational>,
    /// Active verified full lexicographic rank when available.
    pub incumbent_rank: Option<&'a space::Rank>,
    /// Held exact upper limits from prior lexicographic levels.
    pub held_limits: &'a [number::Rational],
    /// Verified dual lower bound for the current node (may come from parent inheritance).
    pub node_lower: Option<&'a number::Rational>,
    /// Whether this node's own LP relaxation produced a safe dual bound.
    pub own_lower_proven: LeafClosureProof,
    /// Parent LP approximate objective value.
    pub objective_approx: f64,
    /// Cooperative cancellation flag.
    pub cancel: Option<&'a AtomicBool>,
}

/// Outcome of verifying an integral relaxation point at a search node.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum IntegralNodeDisposition {
    /// Integral candidate passed all checks, producing an incumbent and optional tie children.
    Accepted {
        /// Verified incumbent candidate.
        incumbent: state::IncumbentState,
        /// Optional tie-order branching children when ties are non-empty.
        children: Vec<store::StoredNode>,
        /// Whether closing this leaf without children is backed by a dual proof.
        closure_proof: LeafClosureProof,
    },
    /// Integral candidate failed lazy checks and produced a child node with appended cuts.
    LazyReenqueue {
        /// Child node inheriting parent basis and newly appended lazy cuts.
        child: Box<store::StoredNode>,
        /// Pool row references activated during this step.
        applied_cut_refs: Vec<row_origin::RowRef>,
        /// Globally valid cuts minted from separated lazy rows.
        emitted_cuts: Vec<cut::Cut>,
    },
    /// Candidate failed verification or completion without viable re-enqueue cuts.
    Rejected,
    /// Candidate failed cutoff dominance; `closure_proof` records whether the node's own
    /// relaxation/box proved the cutoff or only checked one stand-in point.
    CutoffRejected {
        /// Whether closing this subtree by cutoff is backed by a dual proof or singleton box.
        closure_proof: LeafClosureProof,
    },
    /// Candidate verification was cancelled, the fixed-integer completion re-solve stopped on its
    /// work budget and can resume from `resume_basis`, or the completion stayed undecided (no
    /// resume basis), which proves nothing about the subtree and must not close it.
    Paused {
        /// Whether cancellation (rather than the completion work budget) stopped checks.
        cancelled: bool,
        /// Basis reached by the interrupted fixed-integer completion LP, resumed on the next visit.
        resume_basis: Option<basis::BasisState>,
    },
}

/// Verifies an LP-integral point against exact problem, held-level, and lazy constraints,
/// emitting tie children or re-enqueue children with newly separated cuts.
///
/// When the model has continuous columns the candidate comes from the node LP itself: the node
/// basis is optimal for the continuous subproblem with the integer columns at their vertex
/// values, so its exact vertex is reconstructed and verified ([`completion::certify_lp_vertex`])
/// without building or solving another LP. Only when that exact certification fails (the
/// floating-point vertex was a hair off integral, or did not verify) are the integer columns
/// fixed on the working LP and the LP re-solved warm from the node basis; an interrupted
/// re-solve pauses the node with its reached basis so the next visit resumes it. All of this
/// work is charged to `clock`.
pub fn evaluate_integral_node(
    req: IntegralNodeRequest<'_>,
    primals: &[f64],
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    cut_pool: Option<&mut pool::CutPool>,
    node_allocator: &mut store::NodeAllocator,
    clock: &mut clock::DetClock,
) -> Result<IntegralNodeDisposition, branch::BranchError> {
    let prob = &req.ctx.problems.problem;
    if is_bound_dominated(
        prob,
        req.ctx.objective.position,
        req.node_lower,
        req.incumbent_bound,
    ) {
        let closure_proof = confirm_leaf_closure(&req, req.incumbent_bound, trail, lp, clock);
        return Ok(IntegralNodeDisposition::CutoffRejected { closure_proof });
    }

    let int_vals: Vec<i64> = prob
        .columns()
        .iter()
        .map(|(col_id, col_def)| {
            if col_def.integrality() == column::Integrality::Integer {
                primals
                    .get(col_id.slot())
                    .copied()
                    .map_or(0, |v| v.round() as i64)
            } else {
                0
            }
        })
        .collect();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(int_vals.len().max(1)).unwrap_or(u64::MAX),
    );
    let km = &req.ctx.problems.kernel_model;

    let point = if km.num_continuous_cols() > 0 {
        if let Some(partial_lb) = partial_integer_objective_lower_bound(
            km,
            req.ctx.objective.active_slot,
            &int_vals,
            trail,
            clock,
        ) && is_exact_obj_dominated(prob, &req, &partial_lb)
        {
            let closure_proof = confirm_leaf_closure(&req, req.incumbent_bound, trail, lp, clock);
            return Ok(IntegralNodeDisposition::CutoffRejected { closure_proof });
        }
        match node_lp_candidate(&req, &int_vals, lp, clock)? {
            NodeLpCandidate::Exact(values) => candidate::CandidatePoint::ReducedRational(values),
            NodeLpCandidate::CutoffDominated => {
                let closure_proof =
                    confirm_leaf_closure(&req, req.incumbent_bound, trail, lp, clock);
                return Ok(IntegralNodeDisposition::CutoffRejected { closure_proof });
            }
            NodeLpCandidate::Settled(disposition) => return Ok(*disposition),
        }
    } else {
        let vals_i128: Vec<i128> = int_vals.iter().map(|&v| i128::from(v)).collect();
        let (verdict, touched) = km.check_candidate_counted(&vals_i128);
        clock.record(clock::CounterFamily::Scan, touched.max(1));
        if verdict != model::CandidateVerdict::Satisfied {
            return Ok(IntegralNodeDisposition::Rejected);
        }
        let terms = km.level_terms(req.ctx.objective.active_slot);
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(terms.len().max(1)).unwrap_or(u64::MAX),
        );
        if req
            .ctx
            .problems
            .original_problem
            .families()
            .listed()
            .is_empty()
            && let Some(level_spec) = km.levels().get(req.ctx.objective.active_slot)
            && let Some(dot) = model::Model::evaluate_terms_exact(terms, &vals_i128)
            && let Some(obj_exact) = dot.checked_add(level_spec.offset)
            && is_exact_obj_dominated(prob, &req, &number::Rational::from(obj_exact))
        {
            let closure_proof = confirm_leaf_closure(&req, req.incumbent_bound, trail, lp, clock);
            return Ok(IntegralNodeDisposition::CutoffRejected { closure_proof });
        }
        candidate::CandidatePoint::ReducedIntegral(space::Point::new(int_vals))
    };

    let eval_res = candidate::CandidateEvaluator::evaluate(
        candidate::EvalRequest {
            ctx: req.ctx,
            lp_policy: &req.lp_policy,
            incumbent_bound: req.incumbent_bound,
            incumbent_rank: req.incumbent_rank,
            held_limits: req.held_limits,
            cutoff_rule: candidate::CutoffRule::AtMost,
            source: lazy::Source::Node,
        },
        point,
        req.cancel,
        clock,
    );

    if let Some(inc) = eval_res.incumbent {
        let closure_proof =
            confirm_leaf_closure(&req, Some(&inc.candidate.active_value), trail, lp, clock);
        let parent_basis = lp.capture_basis(basis::CaptureWeights::Include);
        let tie_children = spawn::tie_branch_children(
            spawn::TieBranchRequest {
                prob: &req.ctx.problems.problem,
                trail,
                parent_lower: req.node_lower,
                position: req.ctx.objective.position,
                incumbent_bound: req.incumbent_bound,
            },
            req.node,
            Some(&parent_basis),
            node_allocator,
            clock,
        )
        .unwrap_or_default();

        return Ok(IntegralNodeDisposition::Accepted {
            incumbent: inc,
            children: tie_children,
            closure_proof,
        });
    }

    if !eval_res.lazy_rows.is_empty()
        && let Some(pool) = cut_pool
        && let candidate_lazy::LazyCutApplyOutcome::Applied {
            applied_refs,
            newly_minted_cuts,
            ..
        } = candidate_lazy::apply_lazy_rows_to_lp(
            &eval_res.lazy_rows,
            req.ctx,
            pool,
            lp,
            req.node.tree.generation,
            clock,
        )?
        && !applied_refs.is_empty()
    {
        let child_id = node_allocator.next_id();
        let child_basis = lp.capture_basis(basis::CaptureWeights::Include);
        let child = store::StoredNode::lazy_child(
            req.node,
            child_id,
            req.node_lower.cloned(),
            req.objective_approx,
            child_basis,
        );
        return Ok(IntegralNodeDisposition::LazyReenqueue {
            child: Box::new(child),
            applied_cut_refs: applied_refs,
            emitted_cuts: newly_minted_cuts,
        });
    }

    match eval_res.rejection {
        Some(candidate::RejectionReason::Cutoff) => {
            let closure_proof = confirm_leaf_closure(&req, req.incumbent_bound, trail, lp, clock);
            Ok(IntegralNodeDisposition::CutoffRejected { closure_proof })
        }
        Some(candidate::RejectionReason::Cancelled) => Ok(IntegralNodeDisposition::Paused {
            cancelled: true,
            resume_basis: None,
        }),
        _ => Ok(IntegralNodeDisposition::Rejected),
    }
}

/// Confirms whether a closing integral leaf has a proven dual bound dominating `target_bound`
/// (typically the leaf incumbent objective or cutoff bound) or a fixed-singleton column box.
fn confirm_leaf_closure(
    req: &IntegralNodeRequest<'_>,
    target_bound: Option<&number::Rational>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    clock: &mut clock::DetClock,
) -> LeafClosureProof {
    let dominates_target = |lb: &number::Rational| target_bound.is_none_or(|t| lb >= t);
    if req.own_lower_proven == LeafClosureProof::Proven
        && req.node_lower.is_some_and(dominates_target)
    {
        return LeafClosureProof::Proven;
    }
    let prob = &req.ctx.problems.problem;
    let num_cols = prob.columns().len();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(num_cols.max(1)).unwrap_or(u64::MAX),
    );
    let fixed_singleton = prob.columns().iter().all(|(col_id, _)| {
        trail.box_of(col_id).is_some_and(|cbox| {
            matches!(
                (cbox.lower, cbox.upper),
                (domain::Endpoint::Finite(lo), domain::Endpoint::Finite(hi)) if lo == hi
            )
        })
    });
    if fixed_singleton {
        return LeafClosureProof::Proven;
    }
    if let Some(raw) = lp.exact_dual_polish(
        &req.ctx.problems.kernel_model,
        lp.policy().node_work_cap,
        clock,
        req.cancel,
    ) {
        let polished = req.ctx.objective.snap_rational_to_lattice(&raw);
        if dominates_target(&polished) {
            return LeafClosureProof::Proven;
        }
    }

    LeafClosureProof::Unproved
}

#[must_use]
fn is_exact_obj_dominated(
    prob: &problem::Problem,
    req: &IntegralNodeRequest<'_>,
    bound: &number::Rational,
) -> bool {
    let Some(inc) = req.incumbent_bound else {
        return false;
    };
    if bound > inc {
        return true;
    }

    bound == inc
        && req.ctx.objective.active_slot == 0
        && req.incumbent_rank.is_none()
        && prob.tie().entries().is_empty()
        && req.ctx.objective.position == objective::Position::Last
}

fn partial_integer_objective_lower_bound(
    km: &model::Model,
    obj_slot: usize,
    int_vals: &[i64],
    trail: &trail::BranchTrail,
    clock: &mut clock::DetClock,
) -> Option<number::Rational> {
    let terms = km.level_terms(obj_slot);
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(terms.len().max(1)).unwrap_or(u64::MAX),
    );
    let level_spec = km.levels().get(obj_slot)?;
    let mut sum = level_spec.offset;
    for term in terms {
        let col_spec = km.columns().get(term.column.slot())?;
        let contrib = if col_spec.integrality == column::Integrality::Integer {
            let v = *int_vals.get(term.column.slot())?;
            i128::from(term.coeff).checked_mul(i128::from(v))?
        } else if term.coeff == 0 {
            0
        } else {
            let (lo_ep, hi_ep) = match trail.box_of(term.column) {
                Some(cbox) => (cbox.lower, cbox.upper),
                None => (col_spec.lower, col_spec.upper),
            };
            let ep = if term.coeff > 0 { lo_ep } else { hi_ep };
            match ep {
                domain::Endpoint::Finite(bound) => {
                    i128::from(term.coeff).checked_mul(i128::from(bound))?
                }
                domain::Endpoint::Free => return None,
            }
        };
        sum = sum.checked_add(contrib)?;
    }

    Some(number::Rational::from(sum))
}

enum NodeLpCandidate {
    /// Exact completed point in reduced column order.
    Exact(Vec<number::Rational>),
    /// Safe LP or exact bounds proved the fixed-integer subproblem cannot beat the incumbent.
    CutoffDominated,
    /// The node is settled without a candidate (rejected or paused).
    Settled(Box<IntegralNodeDisposition>),
}

/// Builds the exact candidate of an LP-integral node with continuous columns from the node LP:
/// first by certifying the node basis vertex, then (only if that fails) by a warm, charged,
/// resumable fixed-integer re-solve on the working LP, and last by the reduced exact completion
/// when the working LP's vertex cannot satisfy rows it does not model (indicator payloads).
fn node_lp_candidate(
    req: &IntegralNodeRequest<'_>,
    int_vals: &[i64],
    lp: &mut session::LpSession,
    clock: &mut clock::DetClock,
) -> Result<NodeLpCandidate, branch::BranchError> {
    let prob = &req.ctx.problems.problem;
    let km = &req.ctx.problems.kernel_model;
    if let completion::CompletionStatus::OptimalExact { values } =
        completion::certify_lp_vertex(lp, km, req.cancel, clock)
    {
        return Ok(NodeLpCandidate::Exact(values));
    }

    let fixed: Vec<(column::Id, i64)> = prob
        .columns()
        .iter()
        .filter(|(_, c)| c.integrality() == column::Integrality::Integer)
        .filter_map(|(id, _)| int_vals.get(id.slot()).map(|&v| (id, v)))
        .collect();
    let node_work = lp.policy().node_work_cap;
    let completion_cutoff = req.incumbent_bound.map(|inc| completion::CompletionCutoff {
        lp_cutoff: req.ctx.objective.safe_lp_cutoff(prob, inc),
        canonical_bound: inc,
        offset: req.ctx.objective.offset,
        ties_prune: prob.tie().entries().is_empty()
            && req.ctx.objective.position == objective::Position::Last
            && req.incumbent_rank.is_none(),
    });
    let done = completion::complete_on_working_lp_with_cutoff(
        lp,
        km,
        &fixed,
        completion::WorkingCompletionOptions {
            work: node_work,
            warm: req.node.payload.completion_basis.as_ref(),
            cutoff: completion_cutoff.as_ref(),
        },
        req.cancel,
        clock,
    )
    .map_err(branch::BranchError::Session)?;
    if done.cutoff_dominated {
        return Ok(NodeLpCandidate::CutoffDominated);
    }

    Ok(match done.status {
        completion::CompletionStatus::OptimalExact { values } => NodeLpCandidate::Exact(values),
        completion::CompletionStatus::Undecided
            if clock::CancelToken::flag_cancelled(req.cancel) =>
        {
            NodeLpCandidate::Settled(Box::new(IntegralNodeDisposition::Paused {
                cancelled: true,
                resume_basis: None,
            }))
        }
        completion::CompletionStatus::Undecided if done.resume_basis.is_some() => {
            NodeLpCandidate::Settled(Box::new(IntegralNodeDisposition::Paused {
                cancelled: false,
                resume_basis: done.resume_basis,
            }))
        }
        completion::CompletionStatus::Infeasible => {
            NodeLpCandidate::Settled(Box::new(IntegralNodeDisposition::Rejected))
        }
        completion::CompletionStatus::Undecided => {
            // The working LP relaxes indicator payloads, so its vertex can solve the fixed LP yet
            // fail exact verification. The reduced completion activates those payload rows,
            // charged and capped by the policy node budget. Only a proven infeasible assignment
            // rejects the point; an undecided verdict proves nothing about this subtree, so the
            // node pauses without a resume basis and the worker splits it by fallback branching
            // where it can, instead of closing a subtree that may hold the optimum.
            let comp_req = completion::CompletionRequest::new(km, &fixed, &req.lp_policy)
                .with_objective(req.ctx.objective.active_slot);
            match completion::solve_exact_completion(&comp_req, req.cancel, clock) {
                completion::CompletionStatus::OptimalExact { values } => {
                    NodeLpCandidate::Exact(values)
                }
                completion::CompletionStatus::Infeasible => {
                    NodeLpCandidate::Settled(Box::new(IntegralNodeDisposition::Rejected))
                }
                completion::CompletionStatus::Undecided => {
                    NodeLpCandidate::Settled(Box::new(IntegralNodeDisposition::Paused {
                        cancelled: clock::CancelToken::flag_cancelled(req.cancel),
                        resume_basis: None,
                    }))
                }
            }
        }
    })
}

/// Spawns midpoint branching children when an LP-integral relaxation point failed feasibility or
/// indicator checks while unfixed discrete variables remain open in `trail`.
pub fn fallback_branch_rejected_integral(
    req: IntegralNodeRequest<'_>,
    primals: &[f64],
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    node_allocator: &mut store::NodeAllocator,
    clock: &mut clock::DetClock,
) -> Option<(Box<branch::BranchStep>, Vec<store::StoredNode>)> {
    let prob = &req.ctx.problems.problem;
    let km = &req.ctx.problems.kernel_model;
    let vals: Vec<i128> = prob
        .columns()
        .iter()
        .map(|(col_id, _)| {
            primals
                .get(col_id.slot())
                .copied()
                .filter(|v| v.is_finite())
                .map_or(0, |v| i128::from(v.round() as i64))
        })
        .collect();

    let fb_req = spawn::FallbackBranchRequest {
        prob,
        trail,
        parent_lower: req.node_lower,
        primals_approx: None,
    };
    let parent_basis = lp.capture_basis(basis::CaptureWeights::Include);

    // Prefer branching directly on unfixed indicator literals (or payload integers) for violated indicators.
    for (slot, ind) in km.indicators().iter().enumerate() {
        let lit_val = vals.get(ind.literal.slot()).copied().unwrap_or(0);
        let lit_active = lit_val == i128::from(ind.active_on.value());
        let has_continuous_payload = km.indicator_terms(slot).iter().any(|t| {
            prob.columns()
                .get(t.column)
                .is_some_and(|c| c.integrality() == column::Integrality::Continuous)
        });
        let violated = if has_continuous_payload {
            true
        } else {
            model::Model::evaluate_terms_exact(km.indicator_terms(slot), &vals).is_none_or(|act| {
                let payload_ok = ind.range.contains(act);
                match ind.mode {
                    constraint::IndicatorMode::If => lit_active && !payload_ok,
                    constraint::IndicatorMode::OnlyIf => payload_ok && !lit_active,
                    constraint::IndicatorMode::Iff => lit_active != payload_ok,
                    _ => true,
                }
            })
        };
        if !violated {
            continue;
        }
        if let Some(children) = spawn::split_column_children(
            ind.literal,
            fb_req,
            req.node,
            Some(&parent_basis),
            node_allocator,
            clock,
        ) {
            let step = spawn::fallback_branch_step(&children, req.node_lower.cloned());
            return Some((Box::new(step), children));
        }
        for term in km.indicator_terms(slot) {
            if let Some(children) = spawn::split_column_children(
                term.column,
                fb_req,
                req.node,
                Some(&parent_basis),
                node_allocator,
                clock,
            ) {
                let step = spawn::fallback_branch_step(&children, req.node_lower.cloned());
                return Some((Box::new(step), children));
            }
        }
    }

    let children = spawn::fallback_branch_children(
        fb_req,
        req.node,
        Some(&parent_basis),
        node_allocator,
        clock,
    )?;
    let step = spawn::fallback_branch_step(&children, req.node_lower.cloned());

    Some((Box::new(step), children))
}

/// Mutable worker outputs accumulated across optional in-tree relaxation cut separation.
#[non_exhaustive]
pub struct RelaxSolveTargets<'a> {
    /// Optional synchronized cut pool.
    pub cut_pool: Option<&'a mut pool::CutPool>,
    /// Worker metrics accumulator.
    pub metrics: &'a mut metrics::MetricsDelta,
    /// Globally valid cuts emitted during this step.
    pub emitted_cuts: &'a mut Vec<cut::Cut>,
    /// Active pool row references applied during this step.
    pub applied_cut_refs: &'a mut Vec<row_origin::RowRef>,
}

/// Immutable request parameters for [`solve_relaxation_with_optional_cuts`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct RelaxSolveRequest<'a> {
    /// Active level context.
    pub ctx: &'a state::LevelContext,
    /// Active search node record.
    pub node: &'a store::StoredNode,
    /// Solver policies governing LP bridge and in-tree separation.
    pub mip: policy::MipPolicy,
    /// Whether in-tree cut rounds should execute on optimal fractional relaxations.
    pub tree_cuts_enabled: policy::Switch,
    /// Active verified incumbent objective bound at this level.
    pub incumbent_bound: Option<&'a number::Rational>,
    /// Safe scaled integer LP objective cutoff.
    pub lp_cutoff: Option<i64>,
    /// Cooperative cancellation flag.
    pub cancel: Option<&'a AtomicBool>,
}

/// Solves the current LP relaxation and conditionally triggers one in-tree cut/lazy separation round.
pub fn solve_relaxation_with_optional_cuts(
    req: RelaxSolveRequest<'_>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    targets: RelaxSolveTargets<'_>,
    clock: &mut clock::DetClock,
) -> Result<session::LpOutcome, branch::BranchError> {
    let mut tree_cuts = TreeCutController::default();
    let mut cut_scheduler = scheduler::CutSchedulerState::new(req.mip.cuts.strategy);

    solve_relaxation_with_tree_cuts(
        req,
        trail,
        lp,
        targets,
        &mut tree_cuts,
        &mut cut_scheduler,
        clock,
    )
}

pub(crate) fn solve_relaxation_with_tree_cuts(
    req: RelaxSolveRequest<'_>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    targets: RelaxSolveTargets<'_>,
    tree_cuts: &mut TreeCutController,
    cut_scheduler: &mut scheduler::CutSchedulerState,
    clock: &mut clock::DetClock,
) -> Result<session::LpOutcome, branch::BranchError> {
    let (outcome, _) = solve_relaxation_with_tree_cuts_and_basis(
        req,
        trail,
        lp,
        targets,
        (tree_cuts, cut_scheduler),
        clock,
    )?;

    Ok(outcome)
}

pub(crate) fn solve_relaxation_with_tree_cuts_and_basis(
    req: RelaxSolveRequest<'_>,
    trail: &trail::BranchTrail,
    lp: &mut session::LpSession,
    targets: RelaxSolveTargets<'_>,
    cut_state: (&mut TreeCutController, &mut scheduler::CutSchedulerState),
    clock: &mut clock::DetClock,
) -> Result<(session::LpOutcome, Option<basis::BasisState>), branch::BranchError> {
    let (tree_cuts, cut_scheduler) = cut_state;
    tree_cuts.sync_reset_if_cleared(cut_scheduler);
    let rc_raw_cutoff = (!matches!(req.mip.cert.mode, policy::CertifiedMode::Vipr))
        .then_some(req.incumbent_bound)
        .flatten()
        .map(|inc| {
            req.ctx
                .objective
                .strict_rc_cutoff(&req.ctx.problems.problem, inc)
                - number::Rational::from(req.ctx.objective.offset)
        });
    let lp_req = session::LpRequest::from_policy(&req.mip.lp_bridge)
        .with_cutoff(req.lp_cutoff)
        .with_reduced_costs(if rc_raw_cutoff.is_some() {
            policy::Switch::On
        } else {
            policy::Switch::Off
        });
    targets.metrics.lp_solves = targets.metrics.lp_solves.saturating_add(1);
    let lp_before = clock.spent_sub_ticks();
    let mut lp_outcome = lp
        .solve_with_rc_cutoff(lp_req, rc_raw_cutoff.as_ref(), req.cancel, clock)
        .map_err(branch::BranchError::Session)?;
    targets.metrics.simplex_pivots = targets
        .metrics
        .simplex_pivots
        .saturating_add(lp.last_solve_pivots());
    let lp_delta = clock.spent_sub_ticks().saturating_sub(lp_before);
    targets
        .metrics
        .add_phase_sub_ticks(metrics::Phase::NodeLp, lp_delta);
    targets.metrics.node_lp_sub_ticks = targets.metrics.node_lp_sub_ticks.saturating_add(lp_delta);
    tree_cuts.record_node_lp_work(lp_delta);

    let mut pre_cut_basis: Option<basis::BasisState> = None;
    if req.tree_cuts_enabled.is_on()
        && req.mip.cuts.enabled.is_on()
        && !matches!(req.mip.cert.mode, policy::CertifiedMode::Vipr)
        && let session::LpOutcome::Optimal {
            ref primal,
            ref safe_bound,
            ..
        } = lp_outcome
    {
        let init_lb = safe_bound
            .map(|sb| req.ctx.objective.bound_from_safe(sb.value()))
            .max(req.node.bound.lower.clone());
        let dominated = is_bound_dominated(
            &req.ctx.problems.problem,
            req.ctx.objective.position,
            init_lb.as_ref(),
            req.incumbent_bound,
        );
        let has_fractional_lazy = candidate_lazy::LazyEvaluator::has_fractional_families(
            &req.ctx.problems.original_problem,
        );
        let mut decision = if dominated {
            None
        } else {
            Some(tree_cuts.evaluate_node(
                req.mip.cuts,
                req.node.tree.depth,
                init_lb.as_ref(),
                req.incumbent_bound,
                incumbent_domination_mode(req.ctx),
                cut_scheduler,
            ))
        };
        let mut separate_cuts = decision.is_some_and(|dec| dec.is_eligible());
        if !dominated
            && (separate_cuts || has_fractional_lazy)
            && let Some(pool) = targets.cut_pool
        {
            if let Some(ref mut dec) = decision
                && dec.is_eligible()
            {
                let initial_rows = req.ctx.problems.problem.constraints().linear_count().max(1);
                let initial_nnz = req.ctx.problems.kernel_model.total_nnz().max(1);
                let (dyn_rows, dyn_nnz, scanned_slots) = lp.dynamic_cut_footprint();
                if scanned_slots > 0 {
                    let scan_ops = u64::try_from(scanned_slots)
                        .unwrap_or(u64::MAX)
                        .saturating_add(u64::try_from(dyn_nnz).unwrap_or(u64::MAX));
                    let scan_before = clock.spent_sub_ticks();
                    clock.record(clock::CounterFamily::Scan, scan_ops);
                    let scan_delta = clock.spent_sub_ticks().saturating_sub(scan_before);
                    targets
                        .metrics
                        .add_phase_sub_ticks(metrics::Phase::TreeCuts, scan_delta);
                    tree_cuts.record_tree_cut_scan_work(scan_delta);
                    dec.work_allowance_sub_ticks =
                        dec.work_allowance_sub_ticks.saturating_sub(scan_delta);
                }
                tree_cuts.update_lp_footprint(initial_rows, initial_nnz, dyn_rows, dyn_nnz);
                tree_cuts.refresh_density_decision(req.mip.cuts, dec);
                if dec.work_allowance_sub_ticks == 0 {
                    separate_cuts = false;
                }
            }
            let active_family_bits = if separate_cuts {
                decision
                    .filter(tree_policy::NodeCutDecision::is_eligible)
                    .map(|dec| dec.active_family_bits)
            } else {
                None
            };
            let mut eff_cuts_policy = req.mip.cuts;
            if let Some(bits) = active_family_bits {
                eff_cuts_policy.family_bits = bits;
            }
            let mut controller = tree_cuts.build_node_controller(
                eff_cuts_policy,
                req.node.tree.depth,
                req.ctx,
                lp_delta,
                init_lb.clone(),
                pool,
            );
            let budget = if separate_cuts
                && let Some(dec) = decision.filter(tree_policy::NodeCutDecision::is_eligible)
            {
                tree_cuts.node_round_budget(&controller, &dec, cut_scheduler)
            } else {
                scheduler::RoundBudget::new(0, 0, 0)
            };
            let mut runtime = NodeCutRoundRuntime {
                cut_pool: pool,
                controller: &mut controller,
                budget,
                metrics_delta: targets.metrics,
                clock,
                rc_raw_cutoff: rc_raw_cutoff.clone(),
            };
            let (round_res, round_stats, cut_basis) = run_node_cut_round_with_controller(
                NodeCutRoundRequest {
                    ctx: req.ctx,
                    node: req.node,
                    primals: primal,
                    cuts_policy: eff_cuts_policy,
                    lp_cutoff: req.lp_cutoff,
                    cancel: req.cancel,
                },
                trail,
                lp,
                &mut runtime,
            )?;
            if cut_basis.is_some() {
                pre_cut_basis = cut_basis;
            }
            if separate_cuts {
                tree_cuts.record_round_outcome(
                    req,
                    init_lb.as_ref(),
                    round_stats,
                    round_res.resolved_lp.as_ref(),
                    (&mut controller, cut_scheduler),
                );
            }
            targets.metrics.cuts_applied = targets
                .metrics
                .cuts_applied
                .saturating_add(round_res.cuts_applied_count);
            targets.emitted_cuts.extend(round_res.emitted_cuts);
            targets.applied_cut_refs.extend(round_res.applied_cut_refs);
            if let Some(updated_lp) = round_res.resolved_lp {
                lp_outcome = updated_lp;
            }
        }
    }

    Ok((lp_outcome, pre_cut_basis))
}

fn build_column_sides(
    prob: &problem::Problem,
    trail: &trail::BranchTrail,
) -> Vec<exact::BoundSides> {
    prob.columns()
        .iter()
        .map(|(cid, c)| {
            if let Some(cb) = trail.box_of(cid)
                && let Ok(bounds) = domain::Bounds::steered(cb.lower, cb.upper)
            {
                let lo_auth =
                    if trail.origin_of(cid, domain::Side::Lower) == trail::BoxOrigin::Exact {
                        exact::SideAuthority::Exact
                    } else {
                        exact::SideAuthority::Steering
                    };
                let hi_auth =
                    if trail.origin_of(cid, domain::Side::Upper) == trail::BoxOrigin::Exact {
                        exact::SideAuthority::Exact
                    } else {
                        exact::SideAuthority::Steering
                    };
                exact::BoundSides::new(bounds, lo_auth, hi_auth)
            } else {
                exact::BoundSides::from_column(c)
            }
        })
        .collect()
}

fn build_linear_row_sides(prob: &problem::Problem) -> Vec<exact::BoundSides> {
    prob.constraints()
        .iter()
        .map(|(_, con)| match con.as_linear() {
            Some(lin) => exact::BoundSides::from_linear_constraint(lin),
            None => exact::BoundSides::new(
                domain::Bounds::ZERO,
                exact::SideAuthority::Steering,
                exact::SideAuthority::Steering,
            ),
        })
        .collect()
}

fn float_score_to_ppm(s: f64) -> u64 {
    if !s.is_finite() || s <= 0.0 {
        return 0;
    }
    let scaled = (s * 1_000_000.0).min((u64::MAX / 4) as f64);

    #[expect(
        clippy::cast_possible_truncation,
        reason = "scaled >= 0.0 is clamped strictly below u64::MAX / 4"
    )]
    {
        scaled.round() as u64
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::space::{node as space_node, validity};
    use milp_exact::number;

    use crate::branch::{eval, state, store, trail};

    #[test]
    fn bound_dominance_checks_at_most_and_strictly_better_incumbent() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let _ = mb
            .add_linear_domain(
                vec![(x0, 1), (x1, 1)],
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let lb_five = number::Rational::from(5_i128);
        assert!(eval::is_bound_dominated(
            &prob,
            objective::Position::Last,
            Some(&lb_five),
            Some(&lb_five),
        ));
    }

    #[test]
    fn node_validity_scopes_non_root_nodes_below_self() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let expected_global = prob.validity();
        let ctx = state::LevelContext::new(state::ProblemBundle::unreduced(prob).unwrap(), 0, None);

        let root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
        assert_eq!(eval::node_validity(&ctx, &root), expected_global);

        let mut child = store::StoredNode::root(space_node::NodeId::new(0, 7), 0);
        child.tree.depth = 1;
        assert_eq!(
            eval::node_validity(&ctx, &child),
            validity::Validity::below(space_node::NodeId::new(0, 7))
        );
    }

    #[test]
    fn tree_cut_controller_persists_streaks_and_cools_down_per_family_and_work_share() {
        use milp_core::clock;

        use crate::cuts::{pool, scheduler};
        use crate::lp_bridge::session;
        use crate::policy;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let mut lp =
            session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
        let tr = crate::branch::trail::BranchTrail::from_problem(&ctx.problems.problem).unwrap();
        let mut cpool = pool::CutPool::with_capacity(64);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut metrics_delta = crate::kernel::metrics::MetricsDelta::default();
        let mut tree_cuts = eval::TreeCutController::default();
        let mut cut_sched = scheduler::CutSchedulerState::new(mip.cuts.strategy);

        let nid = space_node::NodeId::new(0, 1);
        let mut node = store::StoredNode::root(nid, 0);
        node.tree.depth = 1;

        let req = eval::RelaxSolveRequest {
            ctx: &ctx,
            node: &node,
            mip,
            tree_cuts_enabled: policy::Switch::On,
            incumbent_bound: None,
            lp_cutoff: None,
            cancel: None,
        };

        // First two zero-yield nodes run separation and trigger per-family cooldown (1 node) while
        // keeping `cuts_active == true` (within work-share budget) and caching static bases.
        for _ in 0..2 {
            let _ = eval::solve_relaxation_with_tree_cuts(
                req,
                &tr,
                &mut lp,
                eval::RelaxSolveTargets {
                    cut_pool: Some(&mut cpool),
                    metrics: &mut metrics_delta,
                    emitted_cuts: &mut Vec::new(),
                    applied_cut_refs: &mut Vec::new(),
                },
                &mut tree_cuts,
                &mut cut_sched,
                &mut clk,
            )
            .unwrap();
        }
        assert_eq!(cut_sched.rounds_completed, 2);
        assert!(cut_sched.cuts_active);
        assert_eq!(tree_cuts.nodes_observed, 2);

        // Node 3 is skipped while all active families cool down for 1 node (zero TreeCuts ticks),
        // then node 4 wakes families back up and increments `rounds_completed` to 3.
        let tree_cuts_before_cd = metrics_delta
            .phase_sub_ticks
            .get(crate::kernel::metrics::Phase::TreeCuts.index())
            .copied()
            .unwrap_or(0);
        let _ = eval::solve_relaxation_with_tree_cuts(
            req,
            &tr,
            &mut lp,
            eval::RelaxSolveTargets {
                cut_pool: Some(&mut cpool),
                metrics: &mut metrics_delta,
                emitted_cuts: &mut Vec::new(),
                applied_cut_refs: &mut Vec::new(),
            },
            &mut tree_cuts,
            &mut cut_sched,
            &mut clk,
        )
        .unwrap();
        let tree_cuts_after_cd = metrics_delta
            .phase_sub_ticks
            .get(crate::kernel::metrics::Phase::TreeCuts.index())
            .copied()
            .unwrap_or(0);
        assert_eq!(cut_sched.rounds_completed, 2);
        assert_eq!(tree_cuts_before_cd, tree_cuts_after_cd);

        let _ = eval::solve_relaxation_with_tree_cuts(
            req,
            &tr,
            &mut lp,
            eval::RelaxSolveTargets {
                cut_pool: Some(&mut cpool),
                metrics: &mut metrics_delta,
                emitted_cuts: &mut Vec::new(),
                applied_cut_refs: &mut Vec::new(),
            },
            &mut tree_cuts,
            &mut cut_sched,
            &mut clk,
        )
        .unwrap();
        assert_eq!(cut_sched.rounds_completed, 3);

        // Work-share gate (`cum_tree_cuts <= cum_node_lp / 8 + 16_384 WU`) disables separation once
        // cumulative tree cuts exceed the share allowance.
        tree_cuts.cum_tree_cuts_sub = clock::DetClock::work_units_to_sub_ticks(32_768);
        let rounds_before_gate = cut_sched.rounds_completed;
        let _ = eval::solve_relaxation_with_tree_cuts(
            req,
            &tr,
            &mut lp,
            eval::RelaxSolveTargets {
                cut_pool: Some(&mut cpool),
                metrics: &mut metrics_delta,
                emitted_cuts: &mut Vec::new(),
                applied_cut_refs: &mut Vec::new(),
            },
            &mut tree_cuts,
            &mut cut_sched,
            &mut clk,
        )
        .unwrap();
        assert_eq!(cut_sched.rounds_completed, rounds_before_gate);
        assert!(!cut_sched.cuts_active);

        // Resetting `cut_sched` clears `tree_cuts` cleanly for a new search phase.
        cut_sched = scheduler::CutSchedulerState::new(mip.cuts.strategy);
        tree_cuts.sync_reset_if_cleared(&cut_sched);
        let _ = eval::solve_relaxation_with_tree_cuts(
            req,
            &tr,
            &mut lp,
            eval::RelaxSolveTargets {
                cut_pool: Some(&mut cpool),
                metrics: &mut metrics_delta,
                emitted_cuts: &mut Vec::new(),
                applied_cut_refs: &mut Vec::new(),
            },
            &mut tree_cuts,
            &mut cut_sched,
            &mut clk,
        )
        .unwrap();
        assert_eq!(cut_sched.rounds_completed, 1);
        assert!(cut_sched.cuts_active);
    }

    #[test]
    fn tree_cut_round_passes_live_tableau_to_separate_gomory_cuts() {
        use milp_core::clock;

        use crate::cuts::{cut, pool};
        use crate::lp_bridge::session;
        use crate::policy;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        // 2 x0 + 2 x1 >= 3 has fractional LP optimum (1, 0.5); Gomory from live tableau cuts x0 + x1 >= 2.
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let mut lp =
            session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
        let tr = crate::branch::trail::BranchTrail::from_problem(&ctx.problems.problem).unwrap();
        let mut cpool = pool::CutPool::with_capacity(64);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let session::LpOutcome::Optimal { primal, .. } = lp
            .solve(
                session::LpRequest::from_policy(&mip.lp_bridge),
                None,
                &mut clk,
            )
            .unwrap()
        else {
            panic!("expected Optimal");
        };

        let nid = space_node::NodeId::new(0, 2);
        let mut node = store::StoredNode::root(nid, 0);
        node.tree.depth = 1;
        let mut cuts_policy = mip.cuts;
        cuts_policy.family_bits = 1_u32 << cut::SeparatorSlot::Gomory.bit();
        let mut metrics_delta = crate::kernel::metrics::MetricsDelta::default();
        let res = eval::run_node_cut_round(
            eval::NodeCutRoundRequest {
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
            &mut metrics_delta,
            &mut clk,
        )
        .unwrap();
        assert!(
            res.cuts_applied_count >= 1,
            "expected live tableau Gomory cut at tree node, got 0"
        );
    }

    #[test]
    fn should_polish_dual_bound_triggers_for_small_gap_or_integer_lattice_window() {
        use crate::policy;

        let inc = milp_exact::number::Rational::from(100_i128);
        let lb_wide = milp_exact::number::Rational::from(99_i128);
        let lb_near_int = milp_exact::number::Rational::new(999_999, 10_000).unwrap();
        // Absent incumbent must never polish, even when node_lb is within 1e-5 below an integer.
        assert!(!eval::should_polish_dual_bound(
            policy::CertifiedMode::Off,
            None,
            Some(&lb_wide),
        ));
        assert!(!eval::should_polish_dual_bound(
            policy::CertifiedMode::Off,
            None,
            Some(&lb_near_int),
        ));
        assert!(!eval::should_polish_dual_bound(
            policy::CertifiedMode::Vipr,
            Some(&inc),
            Some(&milp_exact::number::Rational::new(999_999_999, 10_000_000).unwrap()),
        ));
        // Wide gap (> 1e-7 * max(1, |inc|)) must not polish.
        assert!(!eval::should_polish_dual_bound(
            policy::CertifiedMode::Off,
            Some(&inc),
            Some(&lb_near_int),
        ));
        // Zero or negative gap must not polish.
        assert!(!eval::should_polish_dual_bound(
            policy::CertifiedMode::Off,
            Some(&inc),
            Some(&inc),
        ));
        // Within 1e-7 * max(1, |inc|) and non-Vipr must polish.
        let lb_tiny_gap = milp_exact::number::Rational::new(999_999_990, 10_000_000).unwrap();
        assert!(eval::should_polish_dual_bound(
            policy::CertifiedMode::Off,
            Some(&inc),
            Some(&lb_tiny_gap),
        ));
        assert!(eval::should_polish_dual_bound(
            policy::CertifiedMode::Checked,
            Some(&inc),
            Some(&lb_tiny_gap),
        ));
    }

    #[test]
    fn tree_cuts_gate_uses_eligibility_and_work_share_without_node_count_cliff() {
        use milp_core::clock;

        use crate::cuts::{pool, scheduler};
        use crate::lp_bridge::session;
        use crate::policy;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let mut lp =
            session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
        let tr = crate::branch::trail::BranchTrail::from_problem(&ctx.problems.problem).unwrap();
        let mut cpool = pool::CutPool::with_capacity(64);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut metrics_delta = crate::kernel::metrics::MetricsDelta::default();
        let mut tree_cuts = eval::TreeCutController::default();
        let mut cut_sched = scheduler::CutSchedulerState::new(mip.cuts.strategy);

        let nid = space_node::NodeId::new(0, 1);
        let mut node = store::StoredNode::root(nid, 0);
        node.tree.depth = 1;

        let ineligible_req = eval::RelaxSolveRequest {
            ctx: &ctx,
            node: &node,
            mip: policy::MipPolicy {
                cuts: policy::CutsPolicy {
                    node_rounds: policy::BoundCount::const_new(0),
                    ..mip.cuts
                },
                ..mip
            },
            tree_cuts_enabled: policy::Switch::On,
            incumbent_bound: None,
            lp_cutoff: None,
            cancel: None,
        };
        let _ = eval::solve_relaxation_with_tree_cuts_and_basis(
            ineligible_req,
            &tr,
            &mut lp,
            eval::RelaxSolveTargets {
                cut_pool: Some(&mut cpool),
                metrics: &mut metrics_delta,
                emitted_cuts: &mut Vec::new(),
                applied_cut_refs: &mut Vec::new(),
            },
            (&mut tree_cuts, &mut cut_sched),
            &mut clk,
        )
        .unwrap();
        assert_eq!(cut_sched.rounds_completed, 0);

        let eligible_req = eval::RelaxSolveRequest {
            mip,
            ..ineligible_req
        };
        let _ = eval::solve_relaxation_with_tree_cuts_and_basis(
            eligible_req,
            &tr,
            &mut lp,
            eval::RelaxSolveTargets {
                cut_pool: Some(&mut cpool),
                metrics: &mut metrics_delta,
                emitted_cuts: &mut Vec::new(),
                applied_cut_refs: &mut Vec::new(),
            },
            (&mut tree_cuts, &mut cut_sched),
            &mut clk,
        )
        .unwrap();
        assert_eq!(cut_sched.rounds_completed, 1);
    }

    #[test]
    fn tree_cut_controller_honors_all_configured_families() {
        use crate::cuts::{cut, scheduler, settings};
        use crate::policy;

        let mut cuts_pol = policy::CutsPolicy {
            family_bits: settings::FamilyMask::ALL.bits(),
            ..policy::CutsPolicy::default()
        };
        let mut sched = scheduler::CutSchedulerState::new(cuts_pol.strategy);
        let mut ctrl = eval::TreeCutController::default();

        let active = ctrl
            .can_separate_node(cuts_pol, 1, &mut sched)
            .expect("all configured families should be active");
        let mask = settings::FamilyMask::new(active);
        for slot in cut::SeparatorSlot::ALL {
            assert!(
                mask.contains(slot),
                "expected configured family {slot:?} to remain enabled"
            );
        }

        let aux_bits = (1_u32 << cut::SeparatorSlot::Flow.bit())
            | (1_u32 << cut::SeparatorSlot::StrongCg.bit())
            | (1_u32 << cut::SeparatorSlot::Implied.bit());
        cuts_pol.family_bits = aux_bits;
        assert_eq!(
            ctrl.can_separate_node(cuts_pol, 1, &mut sched),
            Some(aux_bits)
        );
    }

    /// Mixed model with `n` independent blocks `x_i + 2 y_i >= 3`, `x_i` binary, `y_i` in
    /// `[0, 10]`, minimizing `2 x_i + y_i`: the LP optimum `x_i = 0, y_i = 3/2` is integral on
    /// the binaries while every continuous column is fractional.
    fn mixed_integral_ladder(n: usize) -> Arc<milp_core::problem::Problem> {
        let mut mb = builder::Builder::new();
        let mut obj = Vec::new();
        for _ in 0..n {
            let x = mb.add_binary().unwrap();
            let y = mb.add_continuous(0_i64, 10_i64).unwrap();
            mb.add_linear_domain(
                vec![(x, 1), (y, 2)],
                domain::Range::AtLeast(3),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            obj.push((x, 2));
            obj.push((y, 1));
        }
        mb.add_level(
            objective::Sense::Minimize,
            obj,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();

        Arc::new(mb.build().unwrap())
    }

    struct IntegralNodeRun {
        accepted: Option<crate::branch::state::IncumbentState>,
        paused_without_resume: bool,
        charged_sub_ticks: u64,
        engine_ops: u64,
        lp_pivots: u64,
    }

    fn run_integral_node(n: usize) -> IntegralNodeRun {
        run_integral_node_on(&mixed_integral_ladder(n))
    }

    fn run_integral_node_on(prob: &Arc<milp_core::problem::Problem>) -> IntegralNodeRun {
        run_integral_node_with(prob, crate::policy::LpBridgePolicy::default())
    }

    /// Runs integral-node evaluation with the node LP under the default policy and the
    /// evaluation request (which sizes the reduced exact completion) under `request_policy`.
    fn run_integral_node_with(
        prob: &Arc<milp_core::problem::Problem>,
        request_policy: crate::policy::LpBridgePolicy,
    ) -> IntegralNodeRun {
        use milp_core::clock;

        use crate::branch::trail;
        use crate::lp_bridge::session;
        use crate::policy;

        let prob = Arc::clone(prob);
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp =
            session::LpSession::from_kernel_model(&ctx.problems.kernel_model, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let primals = match lp
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
            .unwrap()
        {
            session::LpOutcome::Optimal { primal, .. } => primal,
            other => panic!("expected optimal node LP, got {other:?}"),
        };
        let node = store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
        let br_trail = trail::BranchTrail::from_problem(&prob).unwrap();
        let mut alloc = store::NodeAllocator::new(0, 2);
        let req = eval::IntegralNodeRequest {
            ctx: &ctx,
            node: &node,
            lp_policy: request_policy,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            node_lower: None,
            own_lower_proven: eval::LeafClosureProof::Proven,
            objective_approx: 0.0,
            cancel: None,
        };

        let spent_before = clk.spent_sub_ticks();
        let engine_before = clk.family_count(clock::CounterFamily::Engine);
        let pivots_before = lp.counters().pivots;
        let disp = eval::evaluate_integral_node(
            req, &primals, &br_trail, &mut lp, None, &mut alloc, &mut clk,
        )
        .unwrap();
        let paused_without_resume = matches!(
            disp,
            eval::IntegralNodeDisposition::Paused {
                cancelled: false,
                resume_basis: None,
            }
        );
        let accepted = match disp {
            eval::IntegralNodeDisposition::Accepted { incumbent, .. } => Some(incumbent),
            _ => None,
        };

        IntegralNodeRun {
            accepted,
            paused_without_resume,
            charged_sub_ticks: clk.spent_sub_ticks().saturating_sub(spent_before),
            engine_ops: clk
                .family_count(clock::CounterFamily::Engine)
                .saturating_sub(engine_before),
            lp_pivots: lp.counters().pivots.saturating_sub(pivots_before),
        }
    }

    #[test]
    fn integral_node_with_continuous_columns_is_accepted_from_node_lp_without_completion_solve() {
        let run = run_integral_node(6);
        let inc = run
            .accepted
            .expect("LP-integral node must be accepted from its own basis vertex");
        assert!(inc.exact_proven);
        let half_three = number::Rational::new(3, 2).unwrap();
        for (slot, q) in inc.candidate.rational_values.iter().enumerate() {
            if slot % 2 == 0 {
                assert_eq!(q, &number::Rational::from(0_i128));
            } else {
                assert_eq!(q, &half_three);
            }
        }
        // No simplex work: neither engine operations nor pivots happen during acceptance.
        assert_eq!(run.engine_ops, 0);
        assert_eq!(run.lp_pivots, 0);
        // Reconstruction, verification, and postsolve checks are all charged.
        assert!(run.charged_sub_ticks > 0);
    }

    #[test]
    fn integral_node_acceptance_charge_grows_linearly_across_size_ladder() {
        let sizes = [8_usize, 16, 32, 64];
        let mut charges = Vec::new();
        for &n in &sizes {
            let run = run_integral_node(n);
            assert!(run.accepted.is_some(), "size {n} must be accepted");
            assert_eq!(
                run.engine_ops, 0,
                "size {n} must not run a completion solve"
            );
            assert!(run.charged_sub_ticks > 0);
            charges.push(run.charged_sub_ticks);
        }
        // Doubling the model roughly doubles the charge: no cliffs, no quadratic setup.
        for pair in charges.windows(2) {
            let [small, large] = pair else {
                continue;
            };
            // Ratio in [1.6, 2.5], compared in integers to avoid lossy casts.
            let large10 = large.saturating_mul(10);
            assert!(
                large10 >= small.saturating_mul(16) && large10 <= small.saturating_mul(25),
                "charge ratio {large}/{small} out of the linear band for {charges:?}"
            );
        }
        // Repeatable to the sub-tick.
        let again: Vec<u64> = sizes
            .iter()
            .map(|&n| run_integral_node(n).charged_sub_ticks)
            .collect();
        assert_eq!(again, charges);
    }

    #[test]
    fn integral_node_violating_continuous_indicator_payload_completes_through_reduced_rows() {
        // x binary, y in [0, 10], indicator x = 1 => y >= 5, minimize y - x. The LP relaxes the
        // indicator, so its integral optimum x = 1, y = 0 violates the payload; the node must
        // still be accepted with the completed y = 5 rather than rejected.
        let mut mb = builder::Builder::new();
        let x = mb.add_binary().unwrap();
        let y = mb.add_continuous(0_i64, 10_i64).unwrap();
        mb.add_indicator(
            x,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::If,
            vec![(y, 1_i64)],
            milp_core::problem::scalar::LinearRange::ge(5_i64),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, -1), (y, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());

        let run = run_integral_node_on(&prob);
        let inc = run
            .accepted
            .expect("indicator payload must be completed, not rejected");
        assert_eq!(
            inc.candidate.rational_values,
            vec![
                number::Rational::from(1_i128),
                number::Rational::from(5_i128)
            ]
        );
        assert!(run.charged_sub_ticks > 0);
    }

    #[test]
    fn integral_node_with_undecided_indicator_completion_pauses_instead_of_rejecting() {
        // Same indicator model as above, but the reduced exact completion only gets a single
        // pivot, so it stays undecided. An undecided completion proves nothing about the
        // subtree: the node must pause (so the worker splits or revisits it), never be rejected,
        // because rejection with no branchable column would close a subtree holding the optimum.
        let mut mb = builder::Builder::new();
        let x = mb.add_binary().unwrap();
        let y = mb.add_continuous(0_i64, 10_i64).unwrap();
        mb.add_indicator(
            x,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::If,
            vec![(y, 1_i64)],
            milp_core::problem::scalar::LinearRange::ge(5_i64),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, -1), (y, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let starved = crate::policy::LpBridgePolicy {
            node_work_cap: crate::policy::DetBudget::ZERO,
            ..crate::policy::LpBridgePolicy::default()
        };

        let run = run_integral_node_with(&prob, starved);
        assert!(run.accepted.is_none());
        assert!(run.paused_without_resume);
        assert!(run.charged_sub_ticks > 0);
    }

    #[test]
    fn post_cut_lp_resolve_respects_remaining_frame_budget() {
        use milp_core::clock;
        use milp_simplex::solve as simplex_solve;

        use crate::cuts::{cut, pool};
        use crate::kernel::metrics as kernel_metrics;
        use crate::lp_bridge::session;
        use crate::policy;

        for copies in [1_usize, 2, 4] {
            let mut mb = builder::Builder::new();
            let mut obj_terms = Vec::with_capacity(copies * 2);
            for i in 0..copies {
                let x0 = mb.add_binary().unwrap();
                let x1 = mb.add_binary().unwrap();
                mb.add_linear_domain(
                    vec![(x0, 2), (x1, 2)],
                    domain::Range::AtLeast(3),
                    constraint::Origin::Model(constraint::Tag::new(u32::try_from(i).unwrap())),
                )
                .unwrap();
                obj_terms.push((x0, 1_i64));
                obj_terms.push((x1, 2_i64));
            }
            mb.add_level(
                objective::Sense::Minimize,
                obj_terms,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = Arc::new(mb.build().unwrap());
            let bundle = state::ProblemBundle::unreduced(prob).unwrap();
            let ctx = state::LevelContext::new(bundle, 0, None);
            let mut mip = policy::MipPolicy::default();
            mip.cuts.family_bits = 1_u32 << cut::SeparatorSlot::Gomory.bit();
            let mut lp =
                session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
            let tr =
                crate::branch::trail::BranchTrail::from_problem(&ctx.problems.problem).unwrap();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let session::LpOutcome::Optimal { primal, .. } = lp
                .solve(
                    session::LpRequest::from_policy(&mip.lp_bridge),
                    None,
                    &mut clk,
                )
                .unwrap()
            else {
                panic!("copies={copies}: expected initial Optimal LP");
            };

            let nid = space_node::NodeId::new(0, 2);
            let mut node = store::StoredNode::root(nid, 0);
            node.tree.depth = 1;
            let mut cuts_policy = mip.cuts;
            cuts_policy.family_bits = 1_u32 << cut::SeparatorSlot::Gomory.bit();

            // Measure an uncapped cut round first to calibrate a frame strictly smaller than
            // separation + post-cut LP re-solve (`total_unframed_sub - 1`), so cuts still apply
            // while the post-cut LP re-solve hits the remaining frame budget cleanly.
            let mut unframed_lp =
                session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
            let _ = unframed_lp
                .solve(
                    session::LpRequest::from_policy(&mip.lp_bridge),
                    None,
                    &mut clk,
                )
                .unwrap();
            let mut unframed_pool = pool::CutPool::with_capacity(64);
            let mut unframed_metrics = kernel_metrics::MetricsDelta::new();
            let before_unframed = clk.spent_sub_ticks();
            let unframed_res = eval::run_node_cut_round(
                eval::NodeCutRoundRequest {
                    ctx: &ctx,
                    node: &node,
                    primals: &primal,
                    cuts_policy,
                    lp_cutoff: None,
                    cancel: None,
                },
                &tr,
                &mut unframed_lp,
                &mut unframed_pool,
                &mut unframed_metrics,
                &mut clk,
            )
            .unwrap();
            let total_unframed_sub = clk.spent_sub_ticks().saturating_sub(before_unframed);
            assert!(
                unframed_res.cuts_applied_count > 0,
                "copies={copies}: expected Gomory cuts applied"
            );
            assert!(
                total_unframed_sub > 1,
                "copies={copies}: expected non-trivial unframed work"
            );

            let mut framed_pool = pool::CutPool::with_capacity(64);
            let mut framed_metrics = kernel_metrics::MetricsDelta::new();
            let frame_cap = (total_unframed_sub / 2).max(1);
            let mut frame = clk.push_frame_sub_ticks(frame_cap);
            let framed_res = eval::run_node_cut_round(
                eval::NodeCutRoundRequest {
                    ctx: &ctx,
                    node: &node,
                    primals: &primal,
                    cuts_policy,
                    lp_cutoff: None,
                    cancel: None,
                },
                &tr,
                &mut lp,
                &mut framed_pool,
                &mut framed_metrics,
                frame.clock_mut(),
            )
            .unwrap();
            let _ = frame.finish();
            assert!(
                framed_res.cuts_applied_count > 0,
                "copies={copies}: expected cuts applied before post-cut LP budget halt"
            );
            assert!(
                matches!(
                    framed_res.resolved_lp,
                    Some(session::LpOutcome::Unsolved {
                        cause: simplex_solve::Cause::Budget,
                        ..
                    })
                ),
                "copies={copies}: expected post-cut LP resolve to halt on Budget, got {:?}",
                framed_res.resolved_lp
            );
        }
    }

    #[test]
    fn adaptive_tree_cuts_allow_deep_bound_defining_nodes_and_throttle_distant_shallow_nodes() {
        use milp_core::clock;

        use crate::cuts::{cut, pool, scheduler, tree_policy};
        use crate::lp_bridge::session;
        use crate::policy;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mut mip = policy::MipPolicy::default();
        mip.cuts.family_bits = 1_u32 << cut::SeparatorSlot::Gomory.bit();
        let mut lp =
            session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
        let tr = crate::branch::trail::BranchTrail::from_problem(&ctx.problems.problem).unwrap();
        let mut cpool = pool::CutPool::with_capacity(64);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut metrics_delta = crate::kernel::metrics::MetricsDelta::default();
        let mut tree_cuts = eval::TreeCutController::default();
        let mut cut_sched = scheduler::CutSchedulerState::new(mip.cuts.strategy);

        // Deep node (depth = 20, far beyond legacy node_max_depth = 4) at global bound separates cuts!
        let global_best = number::Rational::from(2_i64);
        let inc = number::Rational::from(10_i64);
        tree_cuts.set_global_dual_bound(Some(&global_best));

        let nid_deep = space_node::NodeId::new(0, 20);
        let mut deep_node = store::StoredNode::root(nid_deep, 0);
        deep_node.tree.depth = 20;
        let deep_req = eval::RelaxSolveRequest {
            ctx: &ctx,
            node: &deep_node,
            mip,
            tree_cuts_enabled: policy::Switch::On,
            incumbent_bound: Some(&inc),
            lp_cutoff: None,
            cancel: None,
        };
        let _ = eval::solve_relaxation_with_tree_cuts(
            deep_req,
            &tr,
            &mut lp,
            eval::RelaxSolveTargets {
                cut_pool: Some(&mut cpool),
                metrics: &mut metrics_delta,
                emitted_cuts: &mut Vec::new(),
                applied_cut_refs: &mut Vec::new(),
            },
            &mut tree_cuts,
            &mut cut_sched,
            &mut clk,
        )
        .unwrap();
        assert_eq!(cut_sched.rounds_completed, 1);
        assert!(cut_sched.total_cuts_applied >= 1);
        assert_eq!(
            tree_cuts
                .family_tracker
                .fail_streak(cut::SeparatorSlot::Gomory),
            0
        );
        assert!(
            tree_cuts
                .family_tracker
                .efficacy_ema(cut::SeparatorSlot::Gomory)
                > 0.0
        );

        // Shallow node (depth = 2) far above global bound is smoothly throttled without running separation.
        let far_lb = number::Rational::from(8_i64);
        let dec_shallow = tree_cuts.evaluate_node(
            mip.cuts,
            2,
            Some(&far_lb),
            Some(&inc),
            tree_policy::IncumbentDominationMode::EqualPermitted,
            &mut cut_sched,
        );
        assert!(!dec_shallow.is_eligible());
        assert_eq!(
            dec_shallow.eligibility,
            tree_policy::NodeCutEligibility::FarFromGlobalBound
        );
    }

    #[test]
    fn tree_cut_controller_advances_global_bound_avoids_nnz_ratchet_and_respects_allowance() {
        use milp_core::clock;

        use crate::cuts::{cut, pool, scheduler, tree_policy};
        use crate::lp_bridge::session;
        use crate::policy;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let tr = crate::branch::trail::BranchTrail::from_problem(&ctx.problems.problem).unwrap();
        let mut lp =
            session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
        let mut cpool = pool::CutPool::with_capacity(32);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut metrics_delta = crate::kernel::metrics::MetricsDelta::default();
        let mut tree_cuts = eval::TreeCutController::default();
        let mut cut_sched = scheduler::CutSchedulerState::new(mip.cuts.strategy);

        // 1. Advancing coordinator global dual bound from 100 -> 118 with incumbent 120 keeps
        //    depth-10 node at 118 eligible with bound_weight = 1.0 (never stalled at 100).
        let b100 = number::Rational::from(100_i64);
        let b118 = number::Rational::from(118_i64);
        let inc120 = number::Rational::from(120_i64);
        tree_cuts.observe_node_bound(Some(&b100));
        tree_cuts.set_global_dual_bound(Some(&b118));
        let dec_adv = tree_cuts.evaluate_node(
            mip.cuts,
            10,
            Some(&b118),
            Some(&inc120),
            tree_policy::IncumbentDominationMode::EqualPermitted,
            &mut cut_sched,
        );
        assert!(dec_adv.is_eligible());
        assert!((dec_adv.bound_weight - 1.0).abs() < 1e-12);

        // 2. Fluctuating dynamic cut footprint (10x20 -> 1x2 -> 10x2) never ratchets phantom nnz.
        tree_cuts.update_lp_footprint(100, 400, 10, 200);
        tree_cuts.update_lp_footprint(100, 400, 1, 2);
        tree_cuts.update_lp_footprint(100, 400, 10, 20);
        let snap = tree_cuts.lp_size_snapshot().expect("lp_size_snapshot");
        assert_eq!(snap.current_rows, 110);
        assert_eq!(snap.current_nnz, 420);
        let hd = tree_policy::DensityHeadroom::compute(
            snap,
            &tree_policy::TreeCutPolicy::from_policy(mip.cuts),
        );
        assert!(
            hd.pressure_milli() <= 260,
            "sparse cuts must not inflate phantom nnz pressure (10% row growth / 1.4x cap = 250): {}",
            hd.pressure_milli()
        );

        // 3. node_round_budget strictly respects tiny work_allowance_sub_ticks and small budget_scale.
        let ctrl = tree_cuts.build_node_controller(mip.cuts, 10, &ctx, 50_000, None, &cpool);
        let tiny_allow_dec = tree_policy::NodeCutDecision {
            eligibility: tree_policy::NodeCutEligibility::Eligible,
            bound_weight: 0.06,
            density_headroom: hd,
            budget_scale: 0.015,
            work_allowance_sub_ticks: 1,
            active_family_bits: 1_u32 << cut::SeparatorSlot::Gomory.bit(),
        };
        let b_tiny = tree_cuts.node_round_budget(&ctrl, &tiny_allow_dec, &cut_sched);
        assert_eq!(b_tiny.work_remaining, 1);

        let scaled_dec = tree_policy::NodeCutDecision {
            work_allowance_sub_ticks: clock::DetClock::work_units_to_sub_ticks(1_000_000),
            ..tiny_allow_dec
        };
        let b_scaled = tree_cuts.node_round_budget(&ctrl, &scaled_dec, &cut_sched);
        assert!(
            b_scaled.work_remaining < eval::MIN_TREE_CUT_WORK_SUB_TICKS,
            "small budget_scale must not be flattened up to 16_384 WU ({})",
            b_scaled.work_remaining
        );

        // 4. Unexecuted trailing families (budget-starved) keep fail_streak == 0 in record_round_outcome.
        let _ = lp
            .solve(
                session::LpRequest::from_policy(&mip.lp_bridge),
                None,
                &mut clk,
            )
            .unwrap();
        let nid = space_node::NodeId::new(0, 3);
        let mut node = store::StoredNode::root(nid, 0);
        node.tree.depth = 5;
        let req = eval::RelaxSolveRequest {
            ctx: &ctx,
            node: &node,
            mip,
            tree_cuts_enabled: policy::Switch::On,
            incumbent_bound: None,
            lp_cutoff: None,
            cancel: None,
        };
        let mut stats = eval::NodeCutRoundStats {
            applied_total: 0,
            nnz_applied: 0,
            sep_work: 100,
            lp_resolve_work: 0,
            applied_by_slot: [0; cut::SeparatorSlot::ALL.len()],
            efficacy_sum_by_slot: [0.0; cut::SeparatorSlot::ALL.len()],
            ran_family_mask: 1_u32 << cut::SeparatorSlot::Gomory.bit(),
            structural_skipped_mask: 0,
            added_rows: 0,
            added_nnz: 0,
        };
        let _ = &mut stats;
        let mut local_ctrl =
            tree_cuts.build_node_controller(mip.cuts, 5, &ctx, 50_000, None, &cpool);
        tree_cuts.record_round_outcome(req, None, stats, None, (&mut local_ctrl, &mut cut_sched));
        assert_eq!(
            tree_cuts
                .family_tracker
                .fail_streak(cut::SeparatorSlot::Gomory),
            1
        );
        assert_eq!(
            tree_cuts
                .family_tracker
                .fail_streak(cut::SeparatorSlot::Implied),
            0
        );
        assert_eq!(
            tree_cuts
                .family_tracker
                .fail_streak(cut::SeparatorSlot::Cglp),
            0
        );
        let _ = (&tr, &mut cpool, &mut metrics_delta);
    }

    #[test]
    fn dominated_and_disabled_nodes_pay_zero_tree_cut_scan_ticks() {
        use milp_core::clock;

        use crate::cuts::{pool, scheduler};
        use crate::lp_bridge::session;
        use crate::policy;

        let mut b = builder::Builder::new();
        let x = b.add_binary().unwrap();
        let y = b.add_binary().unwrap();
        b.add_linear_domain(
            vec![(x, 2), (y, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        b.add_level(
            objective::Sense::Minimize,
            vec![(x, 3), (y, 5)],
            0_i64,
            objective::HoldRule::Exact,
        )
        .unwrap();
        let prob = Arc::new(b.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let tr = crate::branch::trail::BranchTrail::from_problem(&ctx.problems.problem).unwrap();
        let mut lp =
            session::LpSession::from_problem(&ctx.problems.problem, mip.lp_bridge).unwrap();
        // Append dynamic cut rows onto the LP session so `dynamic_cut_footprint().2 > 0`.
        let _ = lp
            .append_integer_rows(&[(&[(x, 1), (y, 1)], domain::Range::AtMost(2))])
            .unwrap();
        assert!(lp.dynamic_cut_footprint().2 > 0);

        let mut cpool = pool::CutPool::with_capacity(16);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut tree_cuts = eval::TreeCutController::default();
        let mut cut_sched = scheduler::CutSchedulerState::new(mip.cuts.strategy);
        let mut node = store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
        node.tree.depth = 3;

        // 1. Dominated node (`incumbent = 0 <= lp_bound`) must pay zero `TreeCuts` scan ticks.
        let mut md_dom = crate::kernel::metrics::MetricsDelta::default();
        let mut emitted = Vec::new();
        let mut applied = Vec::new();
        let dom_inc = number::Rational::from(0_i64);
        let _ = eval::solve_relaxation_with_tree_cuts_and_basis(
            eval::RelaxSolveRequest {
                ctx: &ctx,
                node: &node,
                mip,
                tree_cuts_enabled: policy::Switch::On,
                incumbent_bound: Some(&dom_inc),
                lp_cutoff: None,
                cancel: None,
            },
            &tr,
            &mut lp,
            eval::RelaxSolveTargets {
                cut_pool: Some(&mut cpool),
                metrics: &mut md_dom,
                emitted_cuts: &mut emitted,
                applied_cut_refs: &mut applied,
            },
            (&mut tree_cuts, &mut cut_sched),
            &mut clk,
        )
        .unwrap();
        assert_eq!(
            md_dom
                .phase_sub_ticks
                .get(crate::kernel::metrics::Phase::TreeCuts.index())
                .copied()
                .unwrap_or(0),
            0,
            "dominated node must pay zero TreeCuts scan ticks"
        );

        // 2. Policy-disabled node (`node_rounds = 0`) must also pay zero `TreeCuts` scan ticks.
        let mut mip_dis = mip;
        mip_dis.cuts.node_rounds = policy::BoundCount::const_new(0);
        let mut md_dis = crate::kernel::metrics::MetricsDelta::default();
        let _ = eval::solve_relaxation_with_tree_cuts_and_basis(
            eval::RelaxSolveRequest {
                ctx: &ctx,
                node: &node,
                mip: mip_dis,
                tree_cuts_enabled: policy::Switch::On,
                incumbent_bound: None,
                lp_cutoff: None,
                cancel: None,
            },
            &tr,
            &mut lp,
            eval::RelaxSolveTargets {
                cut_pool: Some(&mut cpool),
                metrics: &mut md_dis,
                emitted_cuts: &mut emitted,
                applied_cut_refs: &mut applied,
            },
            (&mut tree_cuts, &mut cut_sched),
            &mut clk,
        )
        .unwrap();
        assert_eq!(
            md_dis
                .phase_sub_ticks
                .get(crate::kernel::metrics::Phase::TreeCuts.index())
                .copied()
                .unwrap_or(0),
            0,
            "policy-disabled node must pay zero TreeCuts scan ticks"
        );
    }

    #[test]
    fn collect_fractional_candidates_basic_matches_dense_across_width_ladder() {
        use milp_core::clock;

        use crate::lp_bridge::session;
        use crate::policy;

        for (cols, upper_rhs) in [(4_usize, 5_i64), (32, 5), (256, 5), (32, 4)] {
            let mut b = builder::Builder::new();
            let mut vars = Vec::with_capacity(cols);
            for _ in 0..cols {
                vars.push(b.add_binary().unwrap());
            }
            let t0: Vec<_> = vars.iter().map(|&c| (c, 2_i64)).collect();
            let t1: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from((i % 3) + 1).unwrap_or(1)))
                .collect();
            b.add_linear_domain(
                t0,
                domain::Range::AtMost(upper_rhs),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            b.add_linear_domain(
                t1,
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .unwrap();
            let obj: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(i, &c)| (c, -i64::try_from((i % 7) + 1).unwrap_or(1)))
                .collect();
            b.add_level(
                objective::Sense::Minimize,
                obj,
                0_i64,
                objective::HoldRule::Exact,
            )
            .unwrap();
            let prob = Arc::new(b.build().unwrap());
            let tr = trail::BranchTrail::from_problem(&prob).unwrap();
            let lp_pol = policy::LpBridgePolicy::default();
            let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            let req = session::LpRequest::from_policy(&lp_pol);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let primals = match lp.solve(req, None, &mut clk).unwrap() {
                session::LpOutcome::Optimal { primal, .. } => primal,
                other => panic!("cols={cols}: unexpected {other:?}"),
            };

            let conflict_scores: Vec<f64> = (0..cols)
                .map(|i| f64::from(u32::try_from(i % 5).unwrap()))
                .collect();
            let inference_gains: Vec<u64> = (0..cols)
                .map(|i| u64::try_from((i % 4) * 10).unwrap_or(0))
                .collect();
            let expected = eval::collect_fractional_candidates_dense(
                &prob,
                &tr,
                &primals,
                &conflict_scores,
                4.0,
                &inference_gains,
            );
            let basic = eval::collect_fractional_candidates_basic_dense(
                &prob,
                &tr,
                &primals,
                eval::DenseCandidateScores {
                    conflict_scores: &conflict_scores,
                    conflict_max: 4.0,
                    inference_gains: &inference_gains,
                },
                lp.basic_mip_columns(),
            );
            assert_eq!(basic, expected, "cols={cols}, rhs={upper_rhs}");
            let basic_ids: Vec<column::Id> = lp.basic_mip_columns().collect();
            assert_eq!(
                eval::has_fractional_integer_in(&prob, &tr, &primals, basic_ids.into_iter()),
                !expected.is_empty()
            );
        }
    }

    #[test]
    fn integral_node_early_cutoff_and_pure_int_fastpath() {
        use std::sync::Arc;

        use milp_core::clock;
        use milp_core::problem::{builder, column, constraint, objective};

        use crate::branch::trail;
        use crate::lp_bridge::{completion, session};
        use crate::policy;

        let mut pure_dom_ticks = Vec::new();
        let mut mixed_dom_ticks = Vec::new();

        for n in [20_usize, 200, 1000] {
            // Part 1: Pure-integer model (`n` integer variables, 0 continuous variables).
            let mut mb_pure = builder::Builder::new();
            let mut pure_cols = Vec::with_capacity(n);
            for _ in 0..n {
                pure_cols.push(
                    mb_pure
                        .add_column(
                            column::Column::bounded(0, 1, column::Integrality::Integer).unwrap(),
                        )
                        .unwrap(),
                );
            }
            let sum_terms: Vec<(column::Id, i64)> = pure_cols.iter().map(|&c| (c, 1)).collect();
            mb_pure
                .add_linear_domain(
                    sum_terms,
                    domain::Range::AtLeast(1),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .unwrap();
            let obj_terms: Vec<(column::Id, i64)> = pure_cols
                .iter()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from((i % 3) + 1).unwrap_or(1)))
                .collect();
            mb_pure
                .add_level(
                    objective::Sense::Minimize,
                    obj_terms,
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
            let pure_prob = Arc::new(mb_pure.build().unwrap());
            let pure_bundle = state::ProblemBundle::unreduced(Arc::clone(&pure_prob)).unwrap();
            let pure_ctx = state::LevelContext::new(pure_bundle, 0, None);
            let lp_pol = policy::LpBridgePolicy::default();
            let mut pure_lp =
                session::LpSession::from_kernel_model(&pure_ctx.problems.kernel_model, lp_pol)
                    .unwrap();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let pure_primals = match pure_lp
                .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
                .unwrap()
            {
                session::LpOutcome::Optimal { primal, .. } => primal,
                other => panic!("n={n}: expected optimal pure LP, got {other:?}"),
            };
            let pure_node = store::StoredNode::root(space_node::NodeId::new(0, 1), 0);
            let pure_trail = trail::BranchTrail::from_problem(&pure_prob).unwrap();
            let mut alloc = store::NodeAllocator::new(0, 2);

            // Improving pure-int node produces exact proven incumbent with 0 LP resolves.
            let solves_before = pure_lp.counters().solves;
            let disp_acc = eval::evaluate_integral_node(
                eval::IntegralNodeRequest {
                    ctx: &pure_ctx,
                    node: &pure_node,
                    lp_policy: lp_pol,
                    incumbent_bound: None,
                    incumbent_rank: None,
                    held_limits: &[],
                    node_lower: None,
                    own_lower_proven: eval::LeafClosureProof::Unproved,
                    objective_approx: 1.0,
                    cancel: None,
                },
                &pure_primals,
                &pure_trail,
                &mut pure_lp,
                None,
                &mut alloc,
                &mut clk,
            )
            .unwrap();
            let inc = match disp_acc {
                eval::IntegralNodeDisposition::Accepted { incumbent, .. } => incumbent,
                other => panic!("n={n}: expected Accepted pure incumbent, got {other:?}"),
            };
            assert!(inc.exact_proven);
            assert_eq!(inc.candidate.active_value, number::Rational::from(1_i128));
            assert_eq!(pure_lp.counters().solves, solves_before);

            // Dominated pure-int node rejects immediately without completion or LP resolves.
            let inc_bound = number::Rational::from(1_i128);
            let solves_dom_before = pure_lp.counters().solves;
            let t0 = clk.spent_sub_ticks();
            let disp_dom = eval::evaluate_integral_node(
                eval::IntegralNodeRequest {
                    ctx: &pure_ctx,
                    node: &pure_node,
                    lp_policy: lp_pol,
                    incumbent_bound: Some(&inc_bound),
                    incumbent_rank: None,
                    held_limits: &[],
                    node_lower: None,
                    own_lower_proven: eval::LeafClosureProof::Unproved,
                    objective_approx: 1.0,
                    cancel: None,
                },
                &pure_primals,
                &pure_trail,
                &mut pure_lp,
                None,
                &mut alloc,
                &mut clk,
            )
            .unwrap();
            let dt_pure = clk.spent_sub_ticks().saturating_sub(t0);
            assert!(
                matches!(
                    disp_dom,
                    eval::IntegralNodeDisposition::CutoffRejected { .. }
                ),
                "n={n}: expected CutoffRejected, got {disp_dom:?}"
            );
            assert_eq!(pure_lp.counters().solves, solves_dom_before);
            pure_dom_ticks.push(dt_pure);

            // Part 2: Mixed-integer model (`half` integer + `half` continuous variables).
            let half = n / 2;
            let mut mb_mix = builder::Builder::new();
            let mut int_cols = Vec::with_capacity(half);
            let mut cont_cols = Vec::with_capacity(half);
            for _ in 0..half {
                int_cols.push(
                    mb_mix
                        .add_column(
                            column::Column::bounded(0, 1, column::Integrality::Integer).unwrap(),
                        )
                        .unwrap(),
                );
            }
            for _ in 0..half {
                cont_cols.push(
                    mb_mix
                        .add_column(
                            column::Column::bounded(1, 3, column::Integrality::Continuous).unwrap(),
                        )
                        .unwrap(),
                );
            }
            let int_sum: Vec<(column::Id, i64)> = int_cols.iter().map(|&c| (c, 1)).collect();
            mb_mix
                .add_linear_domain(
                    int_sum,
                    domain::Range::AtLeast(1),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .unwrap();
            let Some(&i0) = int_cols.first() else {
                panic!("missing int col");
            };
            let Some(&c0) = cont_cols.first() else {
                panic!("missing cont col");
            };
            mb_mix
                .add_linear_domain(
                    vec![(i0, 1), (c0, 1)],
                    domain::Range::AtLeast(2),
                    constraint::Origin::Model(constraint::Tag::new(1)),
                )
                .unwrap();
            let mut mix_obj: Vec<(column::Id, i64)> =
                int_cols.iter().map(|&c| (c, 5_i64)).collect();
            mix_obj.extend(cont_cols.iter().map(|&c| (c, 1_i64)));
            mb_mix
                .add_level(
                    objective::Sense::Minimize,
                    mix_obj,
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
            let mix_prob = Arc::new(mb_mix.build().unwrap());
            let mix_bundle = state::ProblemBundle::unreduced(Arc::clone(&mix_prob)).unwrap();
            let mix_ctx = state::LevelContext::new(mix_bundle, 0, None);
            let mut mix_lp =
                session::LpSession::from_kernel_model(&mix_ctx.problems.kernel_model, lp_pol)
                    .unwrap();
            let mix_primals = match mix_lp
                .solve(session::LpRequest::from_policy(&lp_pol), None, &mut clk)
                .unwrap()
            {
                session::LpOutcome::Optimal { primal, .. } => primal,
                other => panic!("n={n}: expected optimal mixed LP, got {other:?}"),
            };
            let mix_node = store::StoredNode::root(space_node::NodeId::new(0, 2), 0);
            let mix_trail = trail::BranchTrail::from_problem(&mix_prob).unwrap();

            // Improving mixed-int node accepts exact rational incumbent cleanly.
            let mix_acc = eval::evaluate_integral_node(
                eval::IntegralNodeRequest {
                    ctx: &mix_ctx,
                    node: &mix_node,
                    lp_policy: lp_pol,
                    incumbent_bound: None,
                    incumbent_rank: None,
                    held_limits: &[],
                    node_lower: None,
                    own_lower_proven: eval::LeafClosureProof::Unproved,
                    objective_approx: (5 + half) as f64,
                    cancel: None,
                },
                &mix_primals,
                &mix_trail,
                &mut mix_lp,
                None,
                &mut alloc,
                &mut clk,
            )
            .unwrap();
            assert!(
                matches!(
                    mix_acc,
                    eval::IntegralNodeDisposition::Accepted { incumbent, .. }
                        if incumbent.exact_proven
                ),
                "n={n}: expected Accepted mixed incumbent"
            );

            // Dominated via partial integer+box objective gate makes 0 calls to completion LP.
            let mix_bound = number::Rational::from(i128::try_from(4 + half).unwrap_or(0));
            let mix_solves_before = mix_lp.counters().solves;
            let mix_pivots_before = mix_lp.counters().pivots;
            let t_mix = clk.spent_sub_ticks();
            let mix_dom = eval::evaluate_integral_node(
                eval::IntegralNodeRequest {
                    ctx: &mix_ctx,
                    node: &mix_node,
                    lp_policy: lp_pol,
                    incumbent_bound: Some(&mix_bound),
                    incumbent_rank: None,
                    held_limits: &[],
                    node_lower: None,
                    own_lower_proven: eval::LeafClosureProof::Unproved,
                    objective_approx: (5 + half) as f64,
                    cancel: None,
                },
                &mix_primals,
                &mix_trail,
                &mut mix_lp,
                None,
                &mut alloc,
                &mut clk,
            )
            .unwrap();
            let dt_mix = clk.spent_sub_ticks().saturating_sub(t_mix);
            assert!(
                matches!(
                    mix_dom,
                    eval::IntegralNodeDisposition::CutoffRejected { .. }
                ),
                "n={n}: expected partial-bound CutoffRejected, got {mix_dom:?}"
            );
            assert_eq!(mix_lp.counters().solves, mix_solves_before);
            assert_eq!(mix_lp.counters().pivots, mix_pivots_before);
            mixed_dom_ticks.push(dt_mix);

            // Direct working completion with `CompletionCutoff` exits early as cutoff-dominated.
            let fixed: Vec<(column::Id, i64)> = int_cols
                .iter()
                .map(|&id| {
                    let v = mix_primals
                        .get(id.slot())
                        .copied()
                        .map_or(0, |x| x.round() as i64);
                    (id, v)
                })
                .collect();
            let cut = completion::CompletionCutoff {
                lp_cutoff: mix_ctx.objective.safe_lp_cutoff(&mix_prob, &mix_bound),
                canonical_bound: &mix_bound,
                offset: mix_ctx.objective.offset,
                ties_prune: true,
            };
            let done = completion::complete_on_working_lp_with_cutoff(
                &mut mix_lp,
                &mix_ctx.problems.kernel_model,
                &fixed,
                completion::WorkingCompletionOptions {
                    work: lp_pol.node_work_cap,
                    warm: None,
                    cutoff: Some(&cut),
                },
                None,
                &mut clk,
            )
            .unwrap();
            assert!(done.cutoff_dominated, "n={n}: expected cutoff_dominated");
        }

        for pair in pure_dom_ticks.windows(2) {
            if let (Some(&a), Some(&b)) = (pair.first(), pair.get(1)) {
                assert!(b >= a, "pure_dom_ticks must grow monotonically: {a} -> {b}");
            }
        }
        for pair in mixed_dom_ticks.windows(2) {
            if let (Some(&a), Some(&b)) = (pair.first(), pair.get(1)) {
                assert!(
                    b >= a,
                    "mixed_dom_ticks must grow monotonically: {a} -> {b}"
                );
            }
        }
    }
}
