//! Root heuristic pass execution, unboundedness certification, and reduced-cost table construction.

use std::ops::ControlFlow;
use std::sync::Arc;

use milp_core::{clock, domain, problem, proof, space};
use milp_exact::number;
use milp_heur::{self as heur, dive, scheduler, suite};
use milp_model::kernel::{metrics, regime};
use milp_model::lp_bridge::{session, verify};
use milp_model::policy;

use super::budgets;
use crate::branch::{reduced_costs, state};
use crate::node_tasks::candidates;
use crate::{self as search, clock_merge, commit, node_tasks, pure_lp};

pub(super) fn try_certify_unbounded_at_incumbent(
    ctx: &state::LevelContext,
    active_level: problem::objective::LevelId,
    ray: Option<&proof::Ray>,
    incumbent: &search::IncumbentRecord,
    held_levels: proof::HeldLevels<'_>,
    opts: (&policy::MipPolicy, Option<&clock::CancelToken>),
    clocks: (&mut clock::DetClock, &mut clock::GlobalClock),
) -> Result<Option<proof::Ray>, search::SearchError> {
    let (main_clk, global_clock) = clocks;
    let rem = search::remaining_work_sub_ticks(opts.0, global_clock);
    if rem == Some(0) {
        return Ok(None);
    }
    let res = main_clk
        .run_with_stop(rem, clock::ZeroStop::FloorToOne, |active_clk| {
            pure_lp::ray::original_ray_at_with_held_levels(
                ray.cloned(),
                &ctx.problems.original_problem,
                active_level,
                held_levels,
                Some(incumbent.point.values.as_slice()),
                opts,
                active_clk,
            )
        })
        .value;
    clock_merge::merge_pending(main_clk, global_clock);
    Ok(res?.ok())
}

pub(super) fn build_safe_reduced_cost_table(
    ctx: &state::LevelContext,
    raw: Option<&verify::RawReducedCostBundle>,
    fixings: &reduced_costs::GlobalFixingTable,
    before_lp_fixings: &[(problem::column::Id, domain::Side, i64)],
) -> Option<reduced_costs::SafeReducedCostTable> {
    let bundle = raw?;
    let mut existing = fixings.active_slice(ctx.objective.active_level, None);
    for &(column, side, value) in before_lp_fixings {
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

// Adopts and announces what a root pass verifies, each adoption tightening the cutoff.
struct PassVerifyHost<'a> {
    pass: &'a RootHeurPassContext<'a>,
    global_clock: &'a mut clock::GlobalClock,
    global_metrics: &'a mut metrics::Metrics,
    suite: &'a mut suite::HeurSuite,
    best: &'a mut Option<search::IncumbentRecord>,
    verified: &'a mut Vec<search::IncumbentRecord>,
    observer: &'a mut dyn search::SearchObserver,
    improved: bool,
}

impl candidates::VerifyHost for PassVerifyHost<'_> {
    fn remaining(&self, _clk: &clock::DetClock) -> Option<u64> {
        search::remaining_work_sub_ticks(self.pass.mip_policy, self.global_clock)
    }

    fn input(&self) -> node_tasks::HeurEvalInput<'_> {
        node_tasks::HeurEvalInput {
            ctx: self.pass.ctx,
            mip_policy: self.pass.mip_policy,
            incumbent_bound: self.best.as_ref().map(|b| &b.point.objective),
            incumbent_rank: None,
            held_limits: self.pass.exact_held,
            found_at_node: 0,
            found_work_sub_ticks: self.global_clock.level_sub_ticks(),
            discovery: search::Discovery::new(
                heur::ExecutionStage::Root,
                metrics::Phase::RootHeuristics,
                self.global_clock.cumulative_sub_ticks(),
            ),
            cancel: self.pass.cancel,
        }
    }

    fn charge(&mut self, clk: &mut clock::DetClock) {
        let spent = clock_merge::merge_pending(clk, self.global_clock);
        self.global_metrics
            .record_phase(metrics::Phase::RootHeuristics, spent);
    }

    fn accept(&mut self, record: search::IncumbentRecord) -> ControlFlow<()> {
        let ctx = self.pass.ctx;
        budgets::record_verified_incumbent(self.verified, record.clone());
        if let Some(crushed) = commit::crush_incumbent_for_pool(ctx, &record) {
            self.suite.pool.insert(self.pass.km, crushed);
        }
        if budgets::is_better_incumbent(ctx, &record, self.best.as_ref()) {
            self.improved = true;
            commit::announce_incumbent(
                self.observer,
                ctx.objective.active_level,
                &record,
                self.global_clock.cumulative_sub_ticks(),
            );
            search::adopt_incumbent(self.best, record);
        }
        ControlFlow::Continue(())
    }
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
    let sub_solver =
        crate::sub_solve::SUB_SOLVER.with_ablation(heur_scheduler.ablation_overrides());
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
        sub_presolver: None,
        sub_solver: Some(&sub_solver),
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
    global_clock.absorb(main_clk);

    let mut host = PassVerifyHost {
        pass,
        global_clock,
        global_metrics,
        suite: suite_driver,
        best: best_incumbent,
        verified: verified_pool,
        observer,
        improved: false,
    };
    candidates::verify_candidates_bounded(main_clk, cands, pass.cancel, &mut host);
    let improved = host.improved;

    let total_spent = main_clk.spent_sub_ticks().saturating_sub(t_h);

    Ok((improved, total_spent))
}
