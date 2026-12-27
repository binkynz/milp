//! Deferred root and in-tree heuristic pass execution over live or detached worker LPs.

use milp_core::{clock, invariant, space};
use milp_exact::number;
use milp_heur::{self as heur, dive, scheduler, suite};
use milp_model::kernel::{cert_policy, metrics, regime};

use super::{live_dive, tree_heur_ctx};
use crate::{self as search, epoch};

/// What one heuristic stage of a tree slot runs, and where its work is booked.
struct StagePlan<'a> {
    stage: heur::ExecutionStage,
    phase: metrics::Phase,
    rules: &'a [heur::RuleFamily],
    regime: regime::SearchRegime,
    budget_sub_ticks: u64,
}

/// Starting point of a heuristic stage, and its frame before the stop cap.
struct StageStart {
    relaxed: Option<space::Relaxed>,
    dual_bound_f64: Option<f64>,
    frame_sub_ticks: u64,
}

impl StageStart {
    fn new(
        slot: &super::WorkerSlot,
        view: &super::EpochSharedView,
        node_ctx: &tree_heur_ctx::TreeNodeHeurContext<'_>,
        budget_sub_ticks: u64,
    ) -> Self {
        let (relaxed, dual_bound_f64) =
            tree_heur_ctx::resolve_tree_heur_relaxation(view, slot, node_ctx);
        let comp_headroom = tree_heur_ctx::tree_comp_headroom(view, &slot.heur_suite);

        Self {
            relaxed,
            dual_bound_f64,
            frame_sub_ticks: budget_sub_ticks.saturating_add(comp_headroom),
        }
    }

    /// The remaining work limit is a stop cap only; the rules plan against the frame.
    fn is_empty(&self, node_ctx: &tree_heur_ctx::TreeNodeHeurContext<'_>) -> bool {
        self.frame_sub_ticks == 0 || node_ctx.stop_sub_ticks == Some(0)
    }
}

/// Runs `plan` on the slot's suite and verifies its candidates into `out`, returning the stage's
/// work and the suite's events.
fn run_suite_stage(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
    plan: StagePlan<'_>,
    start: &StageStart,
    node_ctx: &tree_heur_ctx::TreeNodeHeurContext<'_>,
    out: &mut live_dive::TreeHeurOutput,
    cancel: Option<&clock::CancelToken>,
) -> Result<(u64, Vec<scheduler::RuleOutcomeEvent>), search::SearchError> {
    let t0 = slot.state.runtime.clock.spent_sub_ticks();
    let stop_at = node_ctx.stop_sub_ticks.map(|stop| t0.saturating_add(stop));
    let mut h_frame = slot
        .state
        .runtime
        .clock
        .push_bounded_frame_sub_ticks(start.frame_sub_ticks, node_ctx.stop_sub_ticks);
    slot.heur_suite.set_dual_bound(start.dual_bound_f64);
    let live_lp = match node_ctx.live_lp {
        tree_heur_ctx::LiveLpAccess::ReuseWorkerLp => Some(&mut slot.state.relaxation.lp),
        tree_heur_ctx::LiveLpAccess::Detached => None,
    };
    let sub_solver = crate::sub_solve::SUB_SOLVER
        .with_ablation(view.runtime.heur_scheduler.ablation_overrides());
    let cands = slot.heur_suite.run_rules_with_live_lp(
        suite::SuiteStageRequest {
            stage: plan.stage,
            model: &view.ctx.problems.kernel_model,
            active_slot: view.ctx.objective.active_slot,
            relaxation: start.relaxed.as_ref(),
            structure: Some(&view.ctx.problems.structure),
            regime: plan.regime,
            metrics: &view.clock_ctx.metrics,
            stage_budget_sub_ticks: Some(plan.budget_sub_ticks),
            cancel,
            selected_rules: Some(plan.rules),
            sub_presolver: None,
            sub_solver: Some(&sub_solver),
        },
        dive::DiveHints::new()
            .with_root_point(view.primals.root_primals.as_deref().map(Vec::as_slice))
            .with_pseudocosts(Some(slot.state.policies.branch_selector.table())),
        node_ctx.local_boxes,
        live_lp,
        h_frame.clock_mut(),
    )?;
    let _ = h_frame.finish();
    let spent = slot
        .state
        .runtime
        .clock
        .spent_sub_ticks()
        .saturating_sub(t0);
    let sw = slot.heur_suite.last_stage_work();
    let suite_delta = slot.heur_suite.take_last_delta();
    tree_heur_ctx::record_tree_heur_metrics(slot, plan.phase, spent, sw);
    out.heur_delta.cost_samples.extend(suite_delta.cost_samples);
    out.candidates = tree_heur_ctx::evaluate_tree_candidates(slot, view, cands, stop_at, cancel);

    Ok((spent, suite_delta.events))
}

/// Outcome of the best candidate `keep` selects that beats the epoch's incumbent, and the share
/// of the gap it closes.
fn best_outcome(
    view: &super::EpochSharedView,
    candidates: &[search::IncumbentRecord],
    dual_bound_f64: Option<f64>,
    keep: impl Fn(&search::IncumbentRecord) -> bool,
) -> (scheduler::IncumbentOutcome, f64) {
    let best = candidates
        .iter()
        .filter(|c| keep(c))
        .min_by(|a, b| a.point.objective.cmp(&b.point.objective))
        .filter(|c| {
            view.bounds
                .incumbent_bound
                .as_ref()
                .is_none_or(|inc| c.point.objective < *inc)
        });
    let imp_frac = best.map_or(0.0, |best| {
        scheduler::compute_improvement_frac_and_ppm(
            view.bounds.incumbent_bound.as_ref(),
            &best.point.objective,
            dual_bound_f64,
        )
        .0
    });

    (scheduler::IncumbentOutcome::from_option(best), imp_frac)
}

/// Runs the one-shot deferred root pass, within `budget_sub_ticks` plus completion headroom.
pub(super) fn run_deferred_root_pass(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
    node_ctx: tree_heur_ctx::TreeNodeHeurContext<'_>,
    budget_sub_ticks: u64,
    cancel: Option<&clock::CancelToken>,
) -> Result<live_dive::TreeHeurOutput, search::SearchError> {
    const DEFERRED_ROOT_RULES: &[heur::RuleFamily] = &[
        heur::RuleFamily::FeasibilityPump,
        heur::RuleFamily::FeasibilityJump,
        heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Coefficient),
    ];

    let mut out = live_dive::TreeHeurOutput {
        heur_delta: scheduler::SchedulerDelta::new(),
        candidates: Vec::new(),
    };
    let start = StageStart::new(slot, view, &node_ctx, budget_sub_ticks);
    if start.is_empty(&node_ctx) {
        out.heur_delta.mark_deferred_root_fired();
        out.heur_delta.record_rule_outcome(
            heur::ExecutionStage::Root,
            None,
            scheduler::IncumbentOutcome::NoImprovement,
            0.0,
            0,
            0,
        );
        return Ok(out);
    }

    let plan = StagePlan {
        stage: heur::ExecutionStage::Root,
        // The one-shot pass is deferred root work, so the tree pools never pay for it.
        phase: metrics::Phase::RootHeuristics,
        rules: DEFERRED_ROOT_RULES,
        regime: epoch::incumbent_only_regime(
            view.bounds.incumbent_bound.as_ref(),
            &view.clock_ctx.metrics,
            &view.runtime.heur_scheduler,
        ),
        budget_sub_ticks,
    };
    let (spent, events) = run_suite_stage(slot, view, plan, &start, &node_ctx, &mut out, cancel)?;
    let node_lp_sub = tree_heur_ctx::cumulative_node_lp_sub(slot, view);
    attribute_deferred_work(
        view,
        &events,
        spent,
        node_lp_sub,
        start.dual_bound_f64,
        &mut out,
    );
    out.heur_delta.mark_deferred_root_fired();

    Ok(out)
}

/// Splits the deferred pass's `spent` work over the rules that ran, leaving any remainder to an
/// event of its own.
fn attribute_deferred_work(
    view: &super::EpochSharedView,
    events: &[scheduler::RuleOutcomeEvent],
    spent: u64,
    node_lp_sub: u64,
    dual_bound_f64: Option<f64>,
    out: &mut live_dive::TreeHeurOutput,
) {
    let root_lp_sub = view
        .clock_ctx
        .metrics
        .phase_sub_ticks(metrics::Phase::RootLp);
    // Work of each rule, `None` for a rule that did not run.
    let mut rule_work = [None::<u64>; heur::RuleFamily::COUNT];
    for ev in events {
        if let scheduler::RuleLane::Rule { rule: Some(r), .. } = ev.lane
            && let Some(acc) = rule_work.get_mut(r.index())
        {
            *acc = Some(acc.unwrap_or(0).saturating_add(ev.work_spent_sub_ticks));
        }
    }
    let work_of = |rule: heur::RuleFamily| rule_work.get(rule.index()).copied().flatten();
    let mut recorded_total = 0_u64;
    for rule in heur::RuleFamily::ALL {
        let Some(delta_work) = work_of(rule) else {
            continue;
        };
        let (outcome, imp_frac) = best_outcome(view, &out.candidates, dual_bound_f64, |c| {
            c.point.rule == Some(rule)
        });
        let lp_sub = scheduler::tree_lp_axis_sub_ticks(
            rule.lns_class() == heur::LnsClass::Lns,
            node_lp_sub,
            root_lp_sub,
        );
        out.heur_delta.record_rule_outcome(
            heur::ExecutionStage::Root,
            Some(rule),
            outcome,
            imp_frac,
            delta_work,
            lp_sub,
        );
        recorded_total = recorded_total.saturating_add(delta_work);
    }
    let unattributed = spent.saturating_sub(recorded_total);
    if unattributed > 0 || out.heur_delta.events.is_empty() {
        let (outcome, imp_frac) = best_outcome(view, &out.candidates, dual_bound_f64, |c| {
            c.point.rule.is_none_or(|r| work_of(r).is_none())
        });
        out.heur_delta.record_rule_outcome(
            heur::ExecutionStage::Root,
            None,
            outcome,
            imp_frac,
            unattributed,
            0,
        );
    }
}

pub(super) fn dispatch_worker_tree_heur(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
    assignment: &epoch::WorkerEpochAssignment,
    node_ctx: tree_heur_ctx::TreeNodeHeurContext<'_>,
    cancel: Option<&clock::CancelToken>,
) -> Result<live_dive::TreeHeurOutput, search::SearchError> {
    let empty_out = live_dive::TreeHeurOutput {
        heur_delta: scheduler::SchedulerDelta::new(),
        candidates: Vec::new(),
    };
    if view.mip_policy.heur.enabled.is_off()
        || cert_policy::CertificationPolicy::from_policy(view.mip_policy.cert).emit_vipr_certificate
    {
        return Ok(empty_out);
    }

    if assignment.heur_mode == epoch::TreeHeurMode::DeferredRoot {
        if slot.heur_runtime.deferred_root_fired
            || view.runtime.heur_scheduler.is_deferred_root_fired()
        {
            return Ok(empty_out);
        }
        let Some(deferred_budget) = assignment.tree_heur_cap_sub_ticks else {
            return Err(search::SearchError::Invariant {
                detail: invariant::Error::new(&"node_tasks::tree_heur::deferred_root_missing_cap"),
            });
        };
        slot.heur_runtime.deferred_root_fired = true;
        return run_deferred_root_pass(slot, view, node_ctx, deferred_budget, cancel);
    }

    let Some(heur_rule) = assignment.tree_heur else {
        return Ok(empty_out);
    };
    let lns_need = tree_lns_need(view, heur_rule);
    if assignment
        .tree_heur_cap_sub_ticks
        .is_some_and(|cap| cap < lns_need)
    {
        return Ok(empty_out);
    }

    let Some(tree_budget) = compute_tree_heur_budget(
        view,
        heur_rule,
        lns_need,
        assignment.tree_heur_cap_sub_ticks,
    ) else {
        return Ok(empty_out);
    };

    run_tree_heur_pass(slot, view, heur_rule, node_ctx, tree_budget, cancel)
}

/// One useful tree call of the LNS `rule`; `0` for Standard rules.
pub(super) fn tree_lns_need(view: &super::EpochSharedView, rule: heur::RuleFamily) -> u64 {
    if rule.lns_class() == heur::LnsClass::Lns {
        epoch::tree_lns_need_sub_ticks(
            rule,
            epoch::TreeRuleCosts::for_model(
                &view.ctx.problems.kernel_model,
                view.mip_policy.execution.family_weights(),
            ),
            &view.clock_ctx.metrics,
            &view.runtime.heur_scheduler,
            &view.mip_policy.heur.submip,
        )
    } else {
        0
    }
}

/// Runs `heur_rule` as a tree stage, within `budget_sub_ticks` plus completion headroom.
pub(super) fn run_tree_heur_pass(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
    heur_rule: heur::RuleFamily,
    node_ctx: tree_heur_ctx::TreeNodeHeurContext<'_>,
    budget_sub_ticks: u64,
    cancel: Option<&clock::CancelToken>,
) -> Result<live_dive::TreeHeurOutput, search::SearchError> {
    let mut out = live_dive::TreeHeurOutput {
        heur_delta: scheduler::SchedulerDelta::new(),
        candidates: Vec::new(),
    };
    let start = StageStart::new(slot, view, &node_ctx, budget_sub_ticks);
    if start.is_empty(&node_ctx) {
        return Ok(out);
    }
    let dual_bound_f64 = start.dual_bound_f64;
    let plan = StagePlan {
        stage: heur::ExecutionStage::Tree,
        phase: metrics::Phase::TreeHeuristics,
        rules: std::slice::from_ref(&heur_rule),
        regime: regime::SearchRegime::from_f64_bounds_and_metrics(
            view.bounds
                .incumbent_bound
                .as_ref()
                .map(number::Rational::to_f64_lossy),
            None,
            dual_bound_f64,
            &view.clock_ctx.metrics,
            view.runtime.heur_scheduler.global_consecutive_misses(),
            regime::RegimeConfig::default(),
        ),
        budget_sub_ticks,
    };
    let (spent, events) = run_suite_stage(slot, view, plan, &start, &node_ctx, &mut out, cancel)?;

    let node_lp_sub = tree_heur_ctx::cumulative_node_lp_sub(slot, view);
    let root_lp_sub = view
        .clock_ctx
        .metrics
        .phase_sub_ticks(metrics::Phase::RootLp);
    let is_lns = heur_rule.lns_class() == heur::LnsClass::Lns;
    let lp_sub = scheduler::tree_lp_axis_sub_ticks(is_lns, node_lp_sub, root_lp_sub);

    // Propagate any post-incumbent CutoffJump delta from run_rules_with_live_lp so
    // CutoffJump ROI, misses, and spend are merged alongside the primary rule.
    let jump_rule = heur::RuleFamily::CutoffJump;
    let jump_work = if heur_rule != jump_rule {
        rule_work_sub_ticks(&events, jump_rule)
    } else {
        None
    };
    if let Some(jump_spent) = jump_work {
        let (jump_outcome, jump_frac) = best_outcome(view, &out.candidates, dual_bound_f64, |c| {
            c.point.rule == Some(jump_rule)
        });
        out.heur_delta.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(jump_rule),
            jump_outcome,
            jump_frac,
            jump_spent,
            scheduler::tree_lp_axis_sub_ticks(false, node_lp_sub, root_lp_sub),
        );
        out.heur_delta.record_tree_work(jump_spent);
    }

    let jump_work = jump_work.unwrap_or(0);
    let main_spent = spent.saturating_sub(jump_work);
    let (main_outcome, main_frac) = best_outcome(view, &out.candidates, dual_bound_f64, |c| {
        c.point.rule == Some(heur_rule) || jump_work == 0
    });
    out.heur_delta.record_rule_outcome(
        heur::ExecutionStage::Tree,
        Some(heur_rule),
        main_outcome,
        main_frac,
        main_spent,
        lp_sub,
    );
    out.heur_delta.record_tree_work(main_spent);

    Ok(out)
}

/// Work of `rule` over `events`, `None` when it did not run.
fn rule_work_sub_ticks(
    events: &[scheduler::RuleOutcomeEvent],
    rule: heur::RuleFamily,
) -> Option<u64> {
    let mut work = events
        .iter()
        .filter(|ev| {
            matches!(
                ev.lane,
                scheduler::RuleLane::Rule { rule: Some(r), .. } if r == rule
            )
        })
        .map(|ev| ev.work_spent_sub_ticks)
        .peekable();
    work.peek()?;

    Some(work.sum())
}

pub(super) fn compute_tree_heur_budget(
    view: &super::EpochSharedView,
    heur_rule: heur::RuleFamily,
    lns_need_sub_ticks: u64,
    phase_rem_cap_sub_ticks: Option<u64>,
) -> Option<u64> {
    let node_lp_sub = view
        .clock_ctx
        .metrics
        .phase_sub_ticks(metrics::Phase::NodeLp);
    let root_lp_sub = view
        .clock_ctx
        .metrics
        .phase_sub_ticks(metrics::Phase::RootLp);
    let nodes_processed = view.clock_ctx.metrics.nodes_processed();
    let is_lns = heur_rule.lns_class() == heur::LnsClass::Lns;
    let prior_cost = if is_lns {
        lns_need_sub_ticks
    } else {
        epoch::min_useful_tree_cost_sub_ticks(
            heur_rule,
            epoch::TreeRuleCosts::for_model(
                &view.ctx.problems.kernel_model,
                view.mip_policy.execution.family_weights(),
            ),
            &view.clock_ctx.metrics,
            &view.mip_policy.heur,
        )
    };
    let allowance = view.runtime.heur_scheduler.tree_rule_allowance(
        heur_rule,
        node_lp_sub,
        root_lp_sub,
        nodes_processed,
        &view.runtime.search_regime,
        prior_cost,
        &view.mip_policy.heur.submip,
    );
    if !allowance.can_launch || allowance.call_slice_sub_ticks == 0 {
        return None;
    }
    let raw = allowance.call_slice_sub_ticks;
    if is_lns {
        let lns_cap = view.mip_policy.heur.submip.submip_work_cap.sub_ticks();
        let clamped = raw.min(lns_cap);
        if clamped == 0 {
            return None;
        }
        return Some(phase_rem_cap_sub_ticks.map_or(clamped, |cap| clamped.min(cap).max(1)));
    }
    let useful_floor = allowance.min_useful_sub_ticks;
    match phase_rem_cap_sub_ticks {
        None => Some(raw),
        Some(cap) => (cap >= useful_floor).then(|| raw.min(cap).max(1)),
    }
}

/// Smallest useful cost and unified per-call slice of `rule`.
#[cfg(test)]
pub(super) fn standard_rule_bounds(
    view: &super::EpochSharedView,
    rule: heur::RuleFamily,
) -> (u64, u64) {
    let costs = epoch::TreeRuleCosts::for_model(
        &view.ctx.problems.kernel_model,
        view.mip_policy.execution.family_weights(),
    );
    let prior = epoch::min_useful_tree_cost_sub_ticks(
        rule,
        costs,
        &view.clock_ctx.metrics,
        &view.mip_policy.heur,
    );
    let allowance = view.runtime.heur_scheduler.tree_rule_allowance(
        rule,
        view.clock_ctx
            .metrics
            .phase_sub_ticks(metrics::Phase::NodeLp),
        view.clock_ctx
            .metrics
            .phase_sub_ticks(metrics::Phase::RootLp),
        view.clock_ctx.metrics.nodes_processed(),
        &view.runtime.search_regime,
        prior,
        &view.mip_policy.heur.submip,
    );
    (
        allowance.min_useful_sub_ticks,
        allowance.call_slice_sub_ticks,
    )
}
