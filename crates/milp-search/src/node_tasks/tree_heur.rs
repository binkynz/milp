//! Deferred root and in-tree heuristic pass execution over live or detached worker LPs.

use milp_core::clock;
use milp_exact::number;
use milp_heur::{self as heur, dive, scheduler, suite};
use milp_model::kernel::{cert_policy, metrics, regime};

use super::{live_dive, tree_heur_ctx};
use crate::{self as search, epoch};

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
    let (relaxed, dual_bound_f64) =
        tree_heur_ctx::resolve_tree_heur_relaxation(view, slot, &node_ctx);
    let comp_headroom = tree_heur_ctx::tree_comp_headroom(view, &slot.heur_suite);
    let unclipped = budget_sub_ticks.saturating_add(comp_headroom);
    // The remaining work limit is a stop cap only; the rules plan against `unclipped`.
    let stop_cap = node_ctx.stop_sub_ticks;
    if unclipped == 0 || stop_cap == Some(0) {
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

    let t0 = slot.state.runtime.clock.spent_sub_ticks();
    let stop_at = stop_cap.map(|stop| t0.saturating_add(stop));
    let mut h_frame = slot
        .state
        .runtime
        .clock
        .push_bounded_frame_sub_ticks(unclipped, stop_cap);
    slot.heur_suite.set_dual_bound(dual_bound_f64);
    let live_lp = match node_ctx.live_lp {
        tree_heur_ctx::LiveLpAccess::ReuseWorkerLp => Some(&mut slot.state.relaxation.lp),
        tree_heur_ctx::LiveLpAccess::Detached => None,
    };
    let sub_solver = crate::sub_solve::SUB_SOLVER
        .with_ablation(view.runtime.heur_scheduler.ablation_overrides());
    let cands = slot.heur_suite.run_rules_with_live_lp(
        suite::SuiteStageRequest {
            stage: heur::ExecutionStage::Root,
            model: &view.ctx.problems.kernel_model,
            active_slot: view.ctx.objective.active_slot,
            relaxation: relaxed.as_ref(),
            structure: Some(&view.ctx.problems.structure),
            regime: epoch::incumbent_only_regime(
                view.bounds.incumbent_bound.as_ref(),
                &view.clock_ctx.metrics,
                &view.runtime.heur_scheduler,
            ),
            metrics: &view.clock_ctx.metrics,
            stage_budget_sub_ticks: Some(budget_sub_ticks),
            cancel,
            selected_rules: Some(DEFERRED_ROOT_RULES),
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
    // The one-shot pass is deferred root work, so the tree pools never pay for it.
    tree_heur_ctx::record_tree_heur_metrics(slot, metrics::Phase::RootHeuristics, spent, sw);
    out.heur_delta.cost_samples.extend(suite_delta.cost_samples);
    out.candidates = tree_heur_ctx::evaluate_tree_candidates(slot, view, cands, stop_at, cancel);

    let node_lp_sub = tree_heur_ctx::cumulative_node_lp_sub(slot, view);
    let root_lp_sub = view
        .clock_ctx
        .metrics
        .phase_sub_ticks(metrics::Phase::RootLp);
    let mut rule_spent = [0_u64; heur::RuleFamily::COUNT];
    let mut rule_ran = [false; heur::RuleFamily::COUNT];
    for ev in &suite_delta.events {
        if let scheduler::RuleLane::Rule { rule: Some(r), .. } = ev.lane {
            if let Some(acc) = rule_spent.get_mut(r.index()) {
                *acc = acc.saturating_add(ev.work_spent_sub_ticks);
            }
            if let Some(flag) = rule_ran.get_mut(r.index()) {
                *flag = true;
            }
        }
    }
    let mut recorded_total = 0_u64;
    for rule in heur::RuleFamily::ALL {
        if !rule_ran.get(rule.index()).copied().unwrap_or(false) {
            continue;
        }
        let delta_work = rule_spent.get(rule.index()).copied().unwrap_or(0);
        let rule_best = out
            .candidates
            .iter()
            .filter(|c| c.point.rule == Some(rule))
            .min_by(|a, b| a.point.objective.cmp(&b.point.objective))
            .filter(|c| {
                view.bounds
                    .incumbent_bound
                    .as_ref()
                    .is_none_or(|inc| c.point.objective < *inc)
            });
        let (outcome, imp_frac) = if let Some(best) = rule_best {
            (
                scheduler::IncumbentOutcome::FoundIncumbent,
                scheduler::compute_improvement_frac_and_ppm(
                    view.bounds.incumbent_bound.as_ref(),
                    &best.point.objective,
                    dual_bound_f64,
                )
                .0,
            )
        } else {
            (scheduler::IncumbentOutcome::NoImprovement, 0.0)
        };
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
        let unattributed_best = out
            .candidates
            .iter()
            .filter(|c| {
                c.point
                    .rule
                    .is_none_or(|r| !rule_ran.get(r.index()).copied().unwrap_or(false))
            })
            .min_by(|a, b| a.point.objective.cmp(&b.point.objective))
            .filter(|c| {
                view.bounds
                    .incumbent_bound
                    .as_ref()
                    .is_none_or(|inc| c.point.objective < *inc)
            });
        let (unattr_outcome, unattr_frac) = if let Some(best) = unattributed_best {
            (
                scheduler::IncumbentOutcome::FoundIncumbent,
                scheduler::compute_improvement_frac_and_ppm(
                    view.bounds.incumbent_bound.as_ref(),
                    &best.point.objective,
                    dual_bound_f64,
                )
                .0,
            )
        } else {
            (scheduler::IncumbentOutcome::NoImprovement, 0.0)
        };
        out.heur_delta.record_rule_outcome(
            heur::ExecutionStage::Root,
            None,
            unattr_outcome,
            unattr_frac,
            unattributed,
            0,
        );
    }
    out.heur_delta.mark_deferred_root_fired();

    Ok(out)
}

pub(super) fn dispatch_worker_tree_heur(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
    assignment: &epoch::WorkerEpochAssignment,
    mut node_ctx: tree_heur_ctx::TreeNodeHeurContext<'_>,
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
        slot.heur_runtime.deferred_root_fired = true;
        let deferred_budget = assignment
            .tree_heur_cap_sub_ticks
            .unwrap_or_else(|| clock::DetClock::work_units_to_sub_ticks(524_288));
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
    if matches!(
        heur_rule,
        heur::RuleFamily::Rens | heur::RuleFamily::Crossover
    ) {
        node_ctx.local_boxes = None;
    }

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
    let (relaxed, dual_bound_f64) =
        tree_heur_ctx::resolve_tree_heur_relaxation(view, slot, &node_ctx);
    let comp_headroom = tree_heur_ctx::tree_comp_headroom(view, &slot.heur_suite);
    let unclipped = budget_sub_ticks.saturating_add(comp_headroom);
    if unclipped == 0 || node_ctx.stop_sub_ticks == Some(0) {
        return Ok(out);
    }
    let reg = regime::SearchRegime::from_f64_bounds_and_metrics(
        view.bounds
            .incumbent_bound
            .as_ref()
            .map(number::Rational::to_f64_lossy),
        None,
        dual_bound_f64,
        &view.clock_ctx.metrics,
        view.runtime.heur_scheduler.global_consecutive_misses(),
        regime::RegimeConfig::default(),
    );
    let t0 = slot.state.runtime.clock.spent_sub_ticks();
    let stop_at = node_ctx.stop_sub_ticks.map(|stop| t0.saturating_add(stop));
    let mut h_frame = slot
        .state
        .runtime
        .clock
        .push_bounded_frame_sub_ticks(unclipped, node_ctx.stop_sub_ticks);
    let selected_slice = std::slice::from_ref(&heur_rule);
    slot.heur_suite.set_dual_bound(dual_bound_f64);
    let live_lp = match node_ctx.live_lp {
        tree_heur_ctx::LiveLpAccess::ReuseWorkerLp => Some(&mut slot.state.relaxation.lp),
        tree_heur_ctx::LiveLpAccess::Detached => None,
    };
    let sub_solver = crate::sub_solve::SUB_SOLVER
        .with_ablation(view.runtime.heur_scheduler.ablation_overrides());
    let cands = slot.heur_suite.run_rules_with_live_lp(
        suite::SuiteStageRequest {
            stage: heur::ExecutionStage::Tree,
            model: &view.ctx.problems.kernel_model,
            active_slot: view.ctx.objective.active_slot,
            relaxation: relaxed.as_ref(),
            structure: Some(&view.ctx.problems.structure),
            regime: reg,
            metrics: &view.clock_ctx.metrics,
            stage_budget_sub_ticks: Some(budget_sub_ticks),
            cancel,
            selected_rules: Some(selected_slice),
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
    out.heur_delta.cost_samples.extend(suite_delta.cost_samples);
    tree_heur_ctx::record_tree_heur_metrics(slot, metrics::Phase::TreeHeuristics, spent, sw);
    out.candidates = tree_heur_ctx::evaluate_tree_candidates(slot, view, cands, stop_at, cancel);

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
    let jump_spent: u64 = if heur_rule != jump_rule {
        suite_delta
            .events
            .iter()
            .filter_map(|ev| match ev.lane {
                scheduler::RuleLane::Rule { rule: Some(r), .. } if r == jump_rule => {
                    Some(ev.work_spent_sub_ticks)
                }
                _ => None,
            })
            .sum()
    } else {
        0
    };
    let jump_ran = heur_rule != jump_rule
        && suite_delta.events.iter().any(|ev| {
            matches!(
                ev.lane,
                scheduler::RuleLane::Rule { rule: Some(r), .. } if r == jump_rule
            )
        });
    let jump_work = if jump_ran {
        let jump_cand = out
            .candidates
            .iter()
            .filter(|c| c.point.rule == Some(jump_rule))
            .min_by(|a, b| a.point.objective.cmp(&b.point.objective))
            .filter(|c| {
                view.bounds
                    .incumbent_bound
                    .as_ref()
                    .is_none_or(|inc| c.point.objective < *inc)
            });
        let (jump_outcome, jump_frac) = if let Some(c) = jump_cand {
            (
                scheduler::IncumbentOutcome::FoundIncumbent,
                scheduler::compute_improvement_frac_and_ppm(
                    view.bounds.incumbent_bound.as_ref(),
                    &c.point.objective,
                    dual_bound_f64,
                )
                .0,
            )
        } else {
            (scheduler::IncumbentOutcome::NoImprovement, 0.0)
        };
        out.heur_delta.record_rule_outcome(
            heur::ExecutionStage::Tree,
            Some(jump_rule),
            jump_outcome,
            jump_frac,
            jump_spent,
            scheduler::tree_lp_axis_sub_ticks(false, node_lp_sub, root_lp_sub),
        );
        out.heur_delta.record_tree_work(jump_spent);
        jump_spent
    } else {
        0
    };

    let main_spent = spent.saturating_sub(jump_work);
    let main_cand = out
        .candidates
        .iter()
        .filter(|c| c.point.rule == Some(heur_rule) || jump_work == 0)
        .filter(|c| {
            view.bounds
                .incumbent_bound
                .as_ref()
                .is_none_or(|inc| c.point.objective < *inc)
        })
        .min_by(|a, b| a.point.objective.cmp(&b.point.objective));
    let delta_outcome = scheduler::IncumbentOutcome::from_option(main_cand);
    let main_frac = main_cand.map_or(0.0, |c| {
        scheduler::compute_improvement_frac_and_ppm(
            view.bounds.incumbent_bound.as_ref(),
            &c.point.objective,
            dual_bound_f64,
        )
        .0
    });
    out.heur_delta.record_rule_outcome(
        heur::ExecutionStage::Tree,
        Some(heur_rule),
        delta_outcome,
        main_frac,
        main_spent,
        lp_sub,
    );
    out.heur_delta.record_tree_work(main_spent);

    Ok(out)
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
    let lp_ref = node_lp_sub.saturating_add(root_lp_sub.min(node_lp_sub));
    if heur_rule.lns_class() == heur::LnsClass::Lns {
        // Smoothly scale LNS share from SearchRegime normalized gap, bounding pre-incumbent
        // RENS spend strictly below incumbent-based LNS so Standard discovery isn't crowded out.
        let lns_cap = view.mip_policy.heur.submip.submip_work_cap.sub_ticks();
        let share_frac =
            if heur_rule == heur::RuleFamily::Rens && view.bounds.incumbent_bound.is_none() {
                0.125 + 0.075 * view.runtime.search_regime.normalized_gap()
            } else {
                0.25 + 0.125 * view.runtime.search_regime.normalized_gap()
            };
        let share = ((lp_ref as f64) * share_frac).round() as u64;
        let raw = share.max(lns_need_sub_ticks).min(lns_cap);
        return Some(phase_rem_cap_sub_ticks.map_or(raw, |cap| raw.min(cap).max(1)));
    }

    // A Standard rule gets at least its smallest useful call, or is skipped.
    let (useful_floor, ceiling) = standard_rule_bounds(view, heur_rule);
    let raw = ceiling.max(useful_floor);
    match phase_rem_cap_sub_ticks {
        None => Some(raw),
        Some(cap) => (cap >= useful_floor).then(|| raw.min(cap).max(1)),
    }
}

/// Smallest useful and largest tree budget of `rule`.
pub(super) fn standard_rule_bounds(
    view: &super::EpochSharedView,
    rule: heur::RuleFamily,
) -> (u64, u64) {
    let costs = epoch::TreeRuleCosts::for_model(
        &view.ctx.problems.kernel_model,
        view.mip_policy.execution.family_weights(),
    );
    let heur_pol = &view.mip_policy.heur;
    (
        epoch::min_useful_tree_cost_sub_ticks(
            rule,
            costs,
            &view.clock_ctx.metrics,
            &view.runtime.heur_scheduler,
            heur_pol,
        ),
        epoch::standard_tree_budget_ceiling(rule, costs, &view.clock_ctx.metrics, heur_pol),
    )
}
