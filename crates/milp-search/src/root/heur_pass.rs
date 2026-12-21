//! Root heuristic pass execution, unboundedness certification, and reduced-cost table construction.

use std::sync::Arc;

use milp_core::{clock, domain, problem, proof, space};
use milp_exact::number;
use milp_heur::{self as heur, dive, scheduler, suite};
use milp_model::kernel::{metrics, regime};
use milp_model::lp_bridge::{session, verify};
use milp_model::policy;

use super::budgets::{is_better_incumbent, record_verified_incumbent};
use crate::branch::{reduced_costs, state};
use crate::{self as search, commit, node_tasks, pure_lp};

pub(super) fn try_certify_unbounded_at_incumbent(
    ctx: &state::LevelContext,
    active_level: problem::objective::LevelId,
    ray: Option<&proof::Ray>,
    incumbent: &search::IncumbentRecord,
    held_levels: proof::HeldLevels<'_>,
    opts: (&policy::MipPolicy, Option<&clock::CancelToken>),
    clocks: (&mut clock::DetClock, &mut clock::GlobalClock),
) -> Option<proof::Ray> {
    let (main_clk, global_clock) = clocks;
    let rem = search::remaining_work_sub_ticks(opts.0, global_clock);
    if rem == Some(0) {
        return None;
    }
    let res = search::with_optional_stop_frame(main_clk, rem, |active_clk| {
        pure_lp::original_ray_at_with_held_levels(
            ray.cloned(),
            &ctx.problems.original_problem,
            active_level,
            held_levels,
            Some(incumbent.point.values.as_slice()),
            opts,
            active_clk,
        )
        .ok()
    });
    let d = main_clk.take_delta();
    if d.sub_ticks() > 0 {
        global_clock.merge_deltas([d]);
    }
    res
}

pub(super) fn build_safe_reduced_cost_table(
    ctx: &state::LevelContext,
    raw: Option<&verify::RawReducedCostBundle>,
    fixings: &reduced_costs::GlobalFixingTable,
    before_lp_fixings: &[(problem::column::Id, bool, i64)],
) -> Option<reduced_costs::SafeReducedCostTable> {
    let bundle = raw?;
    let mut existing = fixings.active_slice(ctx.objective.active_level, None);
    for &(column, is_lower, value) in before_lp_fixings {
        let side = if is_lower {
            domain::Side::Lower
        } else {
            domain::Side::Upper
        };
        existing.push(reduced_costs::GlobalFixing::new(
            column,
            side,
            value,
            ctx.objective.base_validity,
        ));
    }

    reduced_costs::SafeReducedCostTable::from_root_outcome(
        ctx.objective.active_level,
        ctx.objective.base_validity,
        ctx.objective.offset,
        &ctx.problems.problem,
        bundle,
        &existing,
    )
}

/// Incumbent state a root heuristic pass adopts into and announces accepted incumbents through.
pub(super) struct RootIncumbentTargets<'a> {
    pub(super) suite: &'a mut suite::HeurSuite,
    pub(super) heur_scheduler: &'a mut scheduler::HeurScheduler,
    pub(super) heur_delta: &'a mut scheduler::SchedulerDelta,
    pub(super) best: &'a mut Option<search::IncumbentRecord>,
    pub(super) verified: &'a mut Vec<search::IncumbentRecord>,
    pub(super) observer: &'a mut dyn search::SearchObserver,
}

pub(super) struct RootHeurPassContext<'a> {
    pub(super) ctx: &'a Arc<state::LevelContext>,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) km: &'a milp_model::kernel::model::Model,
    pub(super) st: &'a milp_model::kernel::structure::Structure,
    pub(super) relaxation: Option<&'a space::Relaxed>,
    pub(super) exact_held: &'a [number::Rational],
    pub(super) search_regime: regime::SearchRegime,
    pub(super) pass_cap: u64,
    pub(super) completion_headroom_cap: u64,
    pub(super) selected_rules: &'a [heur::RuleFamily],
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

pub(super) fn run_root_heur_pass(
    pass: &RootHeurPassContext<'_>,
    targets: RootIncumbentTargets<'_>,
    live_lp: Option<&mut session::LpSession>,
    accounting: (
        &mut clock::GlobalClock,
        &mut metrics::Metrics,
        &mut clock::DetClock,
    ),
) -> Result<(bool, u64), search::SearchError> {
    let RootIncumbentTargets {
        suite: suite_driver,
        heur_scheduler,
        heur_delta,
        best: best_incumbent,
        verified: verified_pool,
        observer,
    } = targets;
    let (global_clock, global_metrics, main_clk) = accounting;
    if matches!(
        search::check_budget(pass.mip_policy, global_clock, pass.cancel),
        clock::CheckOutcome::Stop(_)
    ) {
        return Ok((false, 0));
    }
    // Completions draw on the caller's pool remainder; the suite meters each attempt's grant.
    let comp_headroom = if heur::verify::has_continuous_columns(pass.km) {
        pass.completion_headroom_cap
    } else {
        0
    };
    let unclipped_frame_cap = pass.pass_cap.saturating_add(comp_headroom);
    // The remaining global work only stops the pass (a stop frame); it never sizes the pass
    // budget that the rules plan against.
    let global_rem = search::remaining_work_sub_ticks(pass.mip_policy, global_clock);
    if global_rem == Some(0) {
        return Ok((false, 0));
    }
    let t_h = main_clk.spent_sub_ticks();
    let mut h_frame = main_clk.push_bounded_frame_sub_ticks(unclipped_frame_cap.max(1), global_rem);
    let req = suite::SuiteStageRequest {
        stage: heur::ExecutionStage::Root,
        model: pass.km,
        active_slot: pass.ctx.objective.active_slot,
        relaxation: pass.relaxation,
        structure: Some(pass.st),
        regime: pass.search_regime,
        metrics: global_metrics,
        stage_budget_sub_ticks: Some(pass.pass_cap),
        cancel: pass.cancel,
        selected_rules: Some(pass.selected_rules),
        sub_presolver: Some(&crate::sub_presolve::PresolveAdapter),
        sub_solver: Some(&crate::sub_solve::SUB_SOLVER),
    };
    let cands = suite_driver.run_rules_with_live_lp(
        req,
        dive::DiveHints::default(),
        None,
        live_lp,
        h_frame.clock_mut(),
    )?;
    let _ = h_frame.finish();
    let stage_delta = suite_driver.take_last_delta();
    heur_scheduler.merge_delta(&stage_delta);
    heur_delta.merge(&stage_delta);
    let spent_h = main_clk.spent_sub_ticks().saturating_sub(t_h);
    let sw = suite_driver.last_stage_work();
    let sub_mip_ticks = sw.sub_mip_sub_ticks.min(spent_h);
    let root_heur_ticks = spent_h.saturating_sub(sub_mip_ticks);
    global_metrics.record_phase(metrics::Phase::RootHeuristics, root_heur_ticks);
    if sub_mip_ticks > 0 {
        global_metrics.record_phase(metrics::Phase::SubMip, sub_mip_ticks);
    }
    if sw.heur_lp_sub_ticks > 0 {
        global_metrics.record_heur_lp(sw.heur_lp_sub_ticks);
    }
    let h_clk = main_clk.take_delta();
    global_clock.merge_deltas([h_clk]);

    let mut improved = false;
    for cand in cands {
        let cand_rem = search::remaining_work_sub_ticks(pass.mip_policy, global_clock);
        if cand_rem == Some(0) || clock::CancelToken::any_cancelled(pass.cancel) {
            break;
        }
        let evaluated = search::with_optional_stop_frame(main_clk, cand_rem, |active_clk| {
            node_tasks::incumbent_from_heur_candidate(
                node_tasks::HeurEvalInput {
                    ctx: pass.ctx,
                    mip_policy: pass.mip_policy,
                    incumbent_bound: best_incumbent.as_ref().map(|b| &b.point.objective),
                    held_limits: pass.exact_held,
                    found_at_node: 0,
                    found_work_sub_ticks: global_clock.level_sub_ticks(),
                    discovery: search::Discovery::new(
                        heur::ExecutionStage::Root,
                        metrics::Phase::RootHeuristics,
                        global_clock.cumulative_sub_ticks(),
                    ),
                    cancel: pass.cancel,
                },
                cand,
                active_clk,
            )
        });
        let eval_clk = main_clk.take_delta();
        if eval_clk.sub_ticks() > 0 {
            global_metrics.record_phase(metrics::Phase::RootHeuristics, eval_clk.sub_ticks());
            global_clock.merge_deltas([eval_clk]);
        }
        let eval_budget_ok = matches!(
            search::check_budget(pass.mip_policy, global_clock, pass.cancel),
            clock::CheckOutcome::Continue
        );
        if let Some(rec) = evaluated
            && eval_budget_ok
        {
            record_verified_incumbent(verified_pool, rec.clone());
            if let Some(crushed) = commit::crush_incumbent_for_pool(pass.ctx, &rec) {
                suite_driver.pool.insert(pass.km, crushed);
            }
            if is_better_incumbent(pass.ctx, &rec, best_incumbent.as_ref()) {
                improved = true;
                commit::announce_incumbent(
                    observer,
                    pass.ctx.objective.active_level,
                    &rec,
                    global_clock.cumulative_sub_ticks(),
                );
                search::adopt_incumbent(best_incumbent, rec);
            }
        }
        if !eval_budget_ok {
            break;
        }
    }

    let total_spent = main_clk.spent_sub_ticks().saturating_sub(t_h);

    Ok((improved, total_spent))
}
