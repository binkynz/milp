//! Stage 1 of Node 0: `BeforeLpGate` implied-fixing propagation and pre-LP primal pipeline.

use std::sync::Arc;

use milp_core::{clock, domain, problem};
use milp_heur as heur;

use super::budgets;
use super::parallel;
use crate::{self as search, before_lp};

pub(super) struct BeforeLpReady {
    pub(super) before_lp_fixings: Vec<(problem::column::Id, domain::Side, i64)>,
    pub(super) root_heur_spent: u64,
    pub(super) deferred_walk: Option<before_lp::DeferredWalkPlan>,
    pub(super) pre_lp_seed: Option<Vec<i64>>,
    pub(super) root_prop: Option<Arc<heur::RootPropagationSnapshot>>,
}

pub(super) enum BeforeLpStageOutcome {
    Continue(BeforeLpReady),
    EarlyReturn(Box<super::RootStageOutcome>),
}

pub(super) fn run_stage_before_lp(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
) -> Result<BeforeLpStageOutcome, search::SearchError> {
    let km = &rctx.ctx.problems.kernel_model;
    let active_level = rctx.ctx.objective.active_level;

    let mut blf: Vec<(problem::column::Id, domain::Side, i64)> = Vec::new();
    let mut blf_heur_spent = 0_u64;
    let mut blf_deferred_walk: Option<before_lp::DeferredWalkPlan> = None;
    let mut blf_seed: Option<Vec<i64>> = None;
    let mut blf_root_prop: Option<Arc<heur::RootPropagationSnapshot>> = None;

    // Stage 1: BeforeLpGate early stages (`BoxRepair`, `FixPropagate`, `Constructive`);
    // `WalkRepair` is deferred until after `ParRoot` obtains a dual bound and LP relaxation.
    let gate_decision = before_lp::BeforeLpGate::decide(
        &rctx.mip_policy.search.before_lp_gate,
        &rctx.mip_policy.heur,
        km,
        rmut.best_incumbent.is_some(),
        usize::from(rctx.execution.workers().get()),
    );
    if !matches!(gate_decision, before_lp::GateDecision::Skip) {
        rmut.observer.on_event(&search::SearchEvent::StageEntered {
            stage: search::DriverStage::BeforeLpGate,
            level: active_level,
        });
        let gate_out = before_lp::BeforeLpGate::execute_mode(
            before_lp::BeforeLpExecRequest {
                ctx: rctx.ctx,
                mip_policy: rctx.mip_policy,
                execution: rctx.execution,
                decision: gate_decision,
                exact_held: rctx.exact_held,
                ablation: rmut.heur_scheduler.ablation_overrides(),
                outer_cap_sub_ticks: rctx.schedule.pre_lp_cap.map(|cap| cap.sub_ticks().max(1)),
                cancel: rctx.cancel,
            },
            before_lp::BeforeLpMode::EarlyOnly,
            rmut.global_clock,
        )?;
        blf_heur_spent =
            blf_heur_spent.saturating_add(parallel::delta_root_heur_spent(&gate_out.delta));
        rmut.global_metrics.merge_delta(&gate_out.delta);
        rmut.heur_scheduler.merge_delta(&gate_out.heur_delta);
        rmut.heur_delta.merge(&gate_out.heur_delta);
        blf = gate_out.implied_fixings;
        blf_deferred_walk = gate_out.deferred_walk;
        blf_seed = gate_out.pre_lp_seed;
        blf_root_prop = gate_out.root_prop;
        if gate_out.proved_infeasible {
            return Ok(BeforeLpStageOutcome::EarlyReturn(Box::new(
                super::RootStageOutcome::Infeasible,
            )));
        }
        if let Some(inc) = gate_out.best_candidate
            && matches!(
                search::check_budget(rctx.mip_policy, rmut.global_clock, rctx.cancel),
                clock::CheckOutcome::Continue
            )
        {
            budgets::record_verified_incumbent(rmut.verified_incumbents, inc.clone());
            if budgets::is_better_incumbent(rctx.ctx, &inc, rmut.best_incumbent.as_ref()) {
                rmut.observer
                    .on_event(&search::SearchEvent::IncumbentAccepted {
                        level: active_level,
                        objective: inc.point.objective.clone(),
                        source: inc.point.source,
                        cumulative_sub_ticks: rmut.global_clock.cumulative_sub_ticks(),
                    });
                search::adopt_incumbent(rmut.best_incumbent, inc);
            }
        }
    }

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(rctx.mip_policy, rmut.global_clock, rctx.cancel)
    {
        let suspended = Some(Box::new(super::SuspendedRootStage {
            point: super::types::RootResumePoint::ParRoot {
                before_lp_fixings: blf,
                lowered: None,
                root_basis: None,
                root_lb: None,
                root_heur_spent: blf_heur_spent,
                deferred_walk: blf_deferred_walk,
            },
            incumbent: rmut.best_incumbent.clone(),
            completion: std::mem::take(rmut.resumed_completion),
            candidate_ray: rmut.candidate_ray.clone(),
        }));
        return Ok(BeforeLpStageOutcome::EarlyReturn(Box::new(
            super::RootStageOutcome::Stopped {
                reason,
                best_dual_bound: None,
                incumbent: rmut.best_incumbent.clone(),
                root_reduced_costs: None,
                suspended,
                candidate_ray: rmut.candidate_ray.clone(),
            },
        )));
    }

    Ok(BeforeLpStageOutcome::Continue(BeforeLpReady {
        before_lp_fixings: blf,
        root_heur_spent: blf_heur_spent,
        deferred_walk: blf_deferred_walk,
        pre_lp_seed: blf_seed,
        root_prop: blf_root_prop,
    }))
}
