//! Stopped and suspended root-stage outcome handlers for single-level solves.

use milp_core::{clock, problem, proof};

use super::super::merge_into_metrics;
use super::super::records;
use super::super::root_helpers;
use crate::{self as search, commit, pure_lp, root};

pub(super) fn handle_root_stopped(
    env: super::RootOutcomeEnv<'_>,
    mut st: super::RootOutcomeState,
    mut acct: super::RootOutcomeAccounting,
    mut stopped: super::RootStoppedFields,
    observer: &mut dyn search::SearchObserver,
) -> Result<super::super::ControlledSliceResult, search::SearchError> {
    let reason = stopped.reason;
    let final_inc = polish_stopped_incumbent(&env, &mut st, &mut acct, &mut stopped, observer)?;
    let gap_closed = records::gap_closed(
        &st.ctx_arc.problems.original_problem,
        stopped.best_dual_bound.as_ref(),
        final_inc.as_ref(),
    );
    let suspended = stopped
        .suspended
        .filter(|_| env.mode != super::super::SolvePhaseMode::Full && !gap_closed);
    let resumable =
        suspended.map(|susp| suspend_root_stage(susp, &mut st, &acct, final_inc.as_ref()));
    let infeasible_or_unbounded_ray = if final_inc.is_none()
        && resumable.is_none()
        && reason != clock::StopReason::Cancelled
        && let Some(ray) = stopped.candidate_ray
    {
        lift_candidate_ray(ray, &env, &st, &mut acct.global_clock)?
    } else {
        None
    };
    finish_root_stop(
        &env,
        st,
        acct,
        records::RootStopOutcomeState {
            reason,
            best_dual_bound: stopped.best_dual_bound,
            final_inc,
            infeasible_or_unbounded_ray,
            root_reduced_costs: stopped.root_reduced_costs,
        },
        resumable,
    )
}

/// Merges the incumbent of a stopped root into the level's, polishing the result when a full
/// solve stopped with work left.
fn polish_stopped_incumbent(
    env: &super::RootOutcomeEnv<'_>,
    st: &mut super::RootOutcomeState,
    acct: &mut super::RootOutcomeAccounting,
    stopped: &mut super::RootStoppedFields,
    observer: &mut dyn search::SearchObserver,
) -> Result<Option<search::IncumbentRecord>, search::SearchError> {
    let merged_inc = commit::merge_inc(st.initial_incumbent.take(), stopped.incumbent.take());
    if env.mode != super::super::SolvePhaseMode::Full
        || matches!(
            stopped.reason,
            clock::StopReason::WorkLimit | clock::StopReason::Cancelled
        )
    {
        return Ok(merged_inc);
    }
    let solutions_found = u32::from(merged_inc.is_some());
    commit::polish::maybe_run_polish(commit::polish::PolishCallContext {
        ctx: &st.ctx_arc,
        mip_policy: env.root_policy,
        current_incumbent: merged_inc,
        held_limits: &st.input.exact_held,
        best_dual: stopped.best_dual_bound.as_ref(),
        global_metrics: &mut acct.global_metrics,
        solutions_found,
        global_clock: &mut acct.global_clock,
        heur_scheduler: &mut acct.heur_scheduler,
        heur_delta: &mut acct.heur_delta,
        cancel: env.cancel,
        observer,
    })
}

/// Packs a suspended root stage for the next slice, carrying its basis into the working state.
fn suspend_root_stage(
    mut susp: Box<root::SuspendedRootStage>,
    st: &mut super::RootOutcomeState,
    acct: &super::RootOutcomeAccounting,
    final_inc: Option<&search::IncumbentRecord>,
) -> super::super::ResumableBlockState {
    susp.incumbent = commit::merge_inc(susp.incumbent, final_inc.cloned());
    if let root::types::RootResumePoint::ParRoot {
        root_basis: Some(ref bas),
        ..
    }
    | root::types::RootResumePoint::RootCuts {
        root_basis: Some(ref bas),
        ..
    }
    | root::types::RootResumePoint::Stage4 {
        root_basis: Some(ref bas),
        ..
    } = susp.point
    {
        st.input.clone_state.carried_basis = Some(bas.clone());
    }
    let mut prior_metrics = std::mem::take(&mut st.prior_metrics);
    merge_into_metrics(&mut prior_metrics, &acct.global_metrics);
    super::super::ResumableBlockState::RootStage(Box::new(super::super::ResumableRootStageState {
        suspended: *susp,
        prior_metrics,
        prior_heur: acct.heur_scheduler.clone(),
    }))
}

/// Restates the presolved candidate ray in the original columns, `None` when it does not verify.
fn lift_candidate_ray(
    ray: proof::Ray,
    env: &super::RootOutcomeEnv<'_>,
    st: &super::RootOutcomeState,
    global_clock: &mut clock::GlobalClock,
) -> Result<Option<proof::Ray>, search::SearchError> {
    let held_ids: Vec<problem::objective::LevelId> =
        st.input.held_limits.iter().map(|h| h.level()).collect();
    let mut ray_clock = clock::DetClock::new(
        clock::WorkerId::MAIN,
        env.mip_policy.execution.family_weights(),
    );
    let orig = pure_lp::ray::original_ray_at_with_held_levels(
        Some(ray),
        &st.ctx_arc.problems.original_problem,
        env.active_level,
        proof::HeldLevels::Only(&held_ids),
        None,
        (env.mip_policy, env.cancel),
        &mut ray_clock,
    );
    global_clock.absorb(&mut ray_clock);

    Ok(orig?.ok())
}

pub(super) fn handle_root_init_ready(
    env: super::RootOutcomeEnv<'_>,
    mut st: super::RootOutcomeState,
    mut acct: super::RootOutcomeAccounting,
    ready: Box<root::RootReadyState>,
) -> Result<super::super::ControlledSliceResult, search::SearchError> {
    let gap_closed = records::gap_closed(
        &st.ctx_arc.problems.original_problem,
        ready.bounds.best_dual_bound.as_ref(),
        ready.bounds.incumbent.as_ref(),
    );
    let outcome = records::RootStopOutcomeState {
        reason: clock::StopReason::WorkLimit,
        best_dual_bound: ready.bounds.best_dual_bound.clone(),
        final_inc: ready.bounds.incumbent.clone(),
        infeasible_or_unbounded_ray: None,
        root_reduced_costs: if gap_closed {
            ready.model.root_reduced_costs.clone()
        } else {
            None
        },
    };
    let resumable = (!gap_closed).then(|| {
        let mut prior_metrics = std::mem::take(&mut st.prior_metrics);
        merge_into_metrics(&mut prior_metrics, &acct.global_metrics);
        super::super::ResumableBlockState::ReadyForTree(Box::new(
            super::super::ResumableReadyState {
                ready: *ready,
                prior_metrics,
                prior_heur: std::mem::take(&mut acct.heur_scheduler),
            },
        ))
    });
    finish_root_stop(&env, st, acct, outcome, resumable)
}

/// Finalizes a Node 0 stop from the level's carried state and accounting.
fn finish_root_stop(
    env: &super::RootOutcomeEnv<'_>,
    st: super::RootOutcomeState,
    #[cfg(feature = "vipr")] mut acct: super::RootOutcomeAccounting,
    #[cfg(not(feature = "vipr"))] acct: super::RootOutcomeAccounting,
    outcome: records::RootStopOutcomeState,
    resumable: Option<super::super::ResumableBlockState>,
) -> Result<super::super::ControlledSliceResult, search::SearchError> {
    root_helpers::finalize_root_stop_result(
        root_helpers::RootStopPayload {
            active_level: env.active_level,
            outcome,
            carryover: records::RootStopCarryover {
                initial_postsolve: st.initial_postsolve,
                table_retention: env.table_retention,
                carried_pseudocost_table: st.carried_pseudocost_table,
                carried_orig_fixings: st.carried_orig_fixings,
            },
            resumable,
            cert: env.root_cert(
                #[cfg(feature = "vipr")]
                &mut acct.vipr_recorder,
            ),
        },
        st.ctx_arc,
        st.input.clone_state,
        &st.fixings_table,
        root_helpers::RootStopAccounting {
            global_metrics: acct.global_metrics,
            heur_delta: acct.heur_delta,
            global_clock: acct.global_clock,
        },
    )
}
