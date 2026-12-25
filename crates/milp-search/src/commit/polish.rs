//! Post-search LNS and interval solution polishing trigger and verification.

use std::sync::Arc;

use milp_core::{clock, problem, space};
use milp_exact::number;
use milp_heur::{self as heur, polish, pool as heur_pool, scheduler};
use milp_model::kernel::{cert_policy, metrics};
use milp_model::policy;

use crate::branch::{candidate, state};
use crate::{self as search, node_tasks};

/// Bundled context invoking [`maybe_run_polish`].
pub(crate) struct PolishCallContext<'a> {
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) current_incumbent: Option<search::IncumbentRecord>,
    pub(crate) held_limits: &'a [number::Rational],
    pub(crate) best_dual: Option<&'a number::Rational>,
    pub(crate) global_metrics: &'a mut metrics::Metrics,
    pub(crate) solutions_found: u32,
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) heur_scheduler: &'a mut scheduler::HeurScheduler,
    pub(crate) heur_delta: &'a mut scheduler::SchedulerDelta,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
    pub(crate) observer: &'a mut dyn search::SearchObserver,
}

/// Executes end-of-search LNS/interval polishing if configured triggers fired cleanly.
///
/// A polish the budget or model refused keeps the incumbent; only broken invariants fail.
pub(crate) fn maybe_run_polish(
    call: PolishCallContext<'_>,
) -> Result<Option<search::IncumbentRecord>, search::SearchError> {
    let ep = &call.mip_policy.search.epoch;
    let Some(inc) = call.current_incumbent.as_ref() else {
        return Ok(None);
    };
    if cert_policy::CertificationPolicy::from_policy(call.mip_policy.cert).emit_vipr_certificate
        || ep.polish.is_off()
        || search::check_budget(call.mip_policy, call.global_clock, call.cancel)
            != clock::CheckOutcome::Continue
    {
        return Ok(call.current_incumbent);
    }

    let (trigger_hit, base_budget) = match ep.polish {
        policy::PolishPolicy::Off => (false, 1),
        policy::PolishPolicy::On { budget } => (true, budget.sub_ticks().max(1)),
        policy::PolishPolicy::Auto { triggers, budget } => {
            let sol_hit = triggers
                .after_solutions
                .is_some_and(|n| call.solutions_found >= n.get());
            let node_hit = triggers
                .after_nodes
                .is_some_and(|n| call.global_metrics.nodes_processed() >= u64::from(n.get()));
            let work_hit = triggers
                .after_work
                .is_some_and(|b| call.global_clock.level_sub_ticks() >= b.sub_ticks());
            let gap_hit = triggers.rel_gap_per_mille.is_some_and(|thr| {
                call.best_dual.is_some_and(|lb| {
                    let inc_f = inc.point.objective.to_f64_lossy();
                    let lb_f = lb.to_f64_lossy();
                    let denom = inc_f.abs().max(lb_f.abs()).max(1.0);
                    let gap_pm = (((inc_f - lb_f).max(0.0) / denom) * 1_000.0) as u32;
                    gap_pm <= thr.get()
                })
            });
            let hit = triggers.any_configured() && (sol_hit || node_hit || work_hit || gap_hit);
            (hit, budget.sub_ticks().max(1))
        }
        _ => (false, 1),
    };
    if !trigger_hit {
        return Ok(call.current_incumbent);
    }
    // The remaining global work is a stop frame only; polish plans against its own budget.
    let global_rem = search::remaining_work_sub_ticks(call.mip_policy, call.global_clock);
    if global_rem == Some(0) {
        return Ok(call.current_incumbent);
    }
    let inc_obj = inc.point.objective.clone();
    let inc_rank = inc.rank_objectives.clone();
    let inc_vals = inc.point.values.clone();
    call.observer.on_event(&search::SearchEvent::StageEntered {
        stage: search::DriverStage::Polish,
        level: call.ctx.objective.active_level,
    });
    let mut clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        call.mip_policy.execution.family_weights(),
    );
    let t0 = clk.spent_sub_ticks();

    let red_seed: Option<Vec<number::Rational>> =
        if inc_vals.len() == call.ctx.problems.kernel_model.num_cols() {
            Some(inc_vals)
        } else {
            let pts: Option<Vec<i64>> = inc_vals
                .iter()
                .map(|r| r.as_i128().and_then(|v| i64::try_from(v).ok()))
                .collect();
            pts.and_then(|p| {
                call.ctx
                    .problems
                    .postsolve
                    .crush(&space::Point::new(p))
                    .ok()
                    .map(|cr| {
                        cr.values()
                            .iter()
                            .map(|&v| number::Rational::from(v))
                            .collect()
                    })
            })
        };

    let pool = heur_pool::CandidatePool::new(4);
    let mut frame = clk.push_bounded_frame_sub_ticks(base_budget, global_rem);
    let sub_solver =
        crate::sub_solve::SUB_SOLVER.with_ablation(call.heur_scheduler.ablation_overrides());
    let polish_res = polish::run_polish(
        &call.ctx.problems.kernel_model,
        polish::PolishRequest {
            pool: &pool,
            incumbent: red_seed.as_deref(),
            heur_policy: &call.mip_policy.heur,
            lp_policy: &call.mip_policy.lp_bridge,
            cfg: polish::PolishConfig {
                mode: ep.polish.mode(),
                ..polish::PolishConfig::default()
            },
            sub_presolver: None,
            sub_solver: Some(&sub_solver),
        },
        call.cancel,
        frame.clock_mut(),
    );
    let _ = frame.finish();
    let spent = clk.spent_sub_ticks().saturating_sub(t0);
    call.global_clock.absorb(&mut clk);
    call.global_metrics
        .record_phase(metrics::Phase::SubMip, spent);
    call.global_metrics.record_heur_lp(spent);

    let mut current = call.current_incumbent;
    let mut outcome = scheduler::IncumbentOutcome::NoImprovement;
    let mut record_polish = |rule: Option<heur::RuleFamily>,
                             out_state: scheduler::IncumbentOutcome| {
        call.heur_scheduler.record_rule_outcome(
            heur::ExecutionStage::Polish,
            rule,
            out_state,
            0.0,
            spent,
            0,
        );
        call.heur_delta.record_rule_outcome(
            heur::ExecutionStage::Polish,
            rule,
            out_state,
            0.0,
            spent,
            0,
        );
    };
    if let Some(cand) = search::SearchError::recoverable(polish_res)?.flatten() {
        let Ok(orig_rats) = call.ctx.problems.postsolve.uncrush_rational(&cand.values) else {
            record_polish(cand.rule, scheduler::IncumbentOutcome::NoImprovement);
            return Ok(current);
        };
        let eval_req = candidate::EvalRequest {
            ctx: call.ctx,
            lp_policy: &call.mip_policy.lp_bridge,
            incumbent_bound: Some(&inc_obj),
            incumbent_rank: None,
            incumbent_exact_rank: None,
            held_limits: call.held_limits,
            cutoff_rule: node_tasks::cutoff_rule_for_ctx(call.ctx),
            source: space::lazy::Source::Heuristic,
        };
        let eval_res = candidate::CandidateEvaluator::evaluate(
            eval_req,
            candidate::CandidatePoint::OriginalRational(orig_rats),
            call.cancel,
            &mut clk,
        );
        if let Some(inc_state) = eval_res.incumbent
            && let Some(new_inc) = node_tasks::incumbent_from_eval_candidate(
                call.ctx,
                &inc_state.candidate,
                heur::CandidateSource::Polish,
                cand.rule,
                call.global_metrics.nodes_processed(),
                call.global_clock.level_sub_ticks(),
                search::Discovery::new(
                    heur::ExecutionStage::Polish,
                    metrics::Phase::SubMip,
                    call.global_clock.cumulative_sub_ticks(),
                ),
            )
            && (new_inc.point.objective < inc_obj
                || (call.ctx.objective.position == problem::objective::Position::Earlier
                    && new_inc.point.objective == inc_obj
                    && new_inc.rank_objectives < inc_rank))
        {
            call.observer
                .on_event(&search::SearchEvent::IncumbentAccepted {
                    level: call.ctx.objective.active_level,
                    objective: new_inc.point.objective.clone(),
                    source: new_inc.point.source,
                    cumulative_sub_ticks: call.global_clock.cumulative_sub_ticks(),
                });
            search::adopt_incumbent(&mut current, new_inc);
            outcome = scheduler::IncumbentOutcome::FoundIncumbent;
        }
        record_polish(cand.rule, outcome);
    } else {
        record_polish(None, scheduler::IncumbentOutcome::NoImprovement);
    }

    Ok(current)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, problem};
    use milp_exact::number;
    use milp_heur::{self as heur, scheduler};
    use milp_model::kernel::metrics;
    use milp_model::{ablation, policy};

    use crate as search;
    use crate::branch::state;

    fn build_polish_knapsack(n: usize) -> (Arc<state::LevelContext>, search::IncumbentRecord) {
        let mut b = problem::builder::Builder::new();
        let mut xs = Vec::with_capacity(n);
        let mut row1 = Vec::with_capacity(n);
        let mut row2 = Vec::with_capacity(n);
        let mut obj = Vec::with_capacity(n);
        for i in 0..n {
            let x = b.add_binary().expect("x");
            xs.push(x);
            let w1 = i64::try_from((i % 7) + 2).expect("w1");
            let w2 = i64::try_from(((i * 3) % 5) + 1).expect("w2");
            let c = -i64::try_from(((i * 5) % 11) + 3).expect("c");
            row1.push((x, w1));
            row2.push((x, w2));
            obj.push((x, c));
        }
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        b.add_linear(row1, problem::scalar::LinearRange::le(29_i64), origin)
            .expect("r1");
        b.add_linear(row2, problem::scalar::LinearRange::le(23_i64), origin)
            .expect("r2");
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).expect("ctx"));
        let inc = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: vec![number::Rational::zero(); n],
                objective: number::Rational::zero(),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![number::Rational::zero()],
        );
        (ctx, inc)
    }

    #[test]
    fn maybe_run_polish_forwards_scheduler_ablation_into_submip() {
        let (ctx, inc) = build_polish_knapsack(24);
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.search.epoch.polish = policy::PolishPolicy::On {
            budget: policy::PolishPolicy::DEFAULT_BUDGET,
        };

        let run = |ab: ablation::AblationOverrides| {
            let mut global_metrics = metrics::Metrics::new();
            let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
            let mut sched = scheduler::HeurScheduler::new(scheduler::SchedulerConfig::default());
            sched.set_ablation_overrides(ab);
            let mut delta = scheduler::SchedulerDelta::new();
            let mut obs = search::NullObserver;
            let _ = super::maybe_run_polish(super::PolishCallContext {
                ctx: &ctx,
                mip_policy: &mip_policy,
                current_incumbent: Some(inc.clone()),
                held_limits: &[],
                best_dual: None,
                global_metrics: &mut global_metrics,
                solutions_found: 1,
                global_clock: &mut global_clock,
                heur_scheduler: &mut sched,
                heur_delta: &mut delta,
                cancel: None,
                observer: &mut obs,
            })
            .expect("polish succeeds");
            global_clock.cumulative_sub_ticks()
        };

        let base = run(ablation::AblationOverrides::default());
        let mut no_cuts = ablation::AblationOverrides::default();
        for fam in ablation::CutFamily::ALL {
            no_cuts.disable(ablation::ComponentId::Cut(fam));
        }
        let ablated = run(no_cuts);
        assert_ne!(
            ablated, base,
            "disabling all cut families on heur_scheduler must change polish sub-MIP work"
        );
    }
}
