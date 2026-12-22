//! Stopped and suspended root-stage outcome handlers for single-level solves.

use milp_core::{clock, problem, proof, space};

use super::super::metrics_merge;
use super::super::records;
use super::super::root_helpers;
#[cfg(feature = "vipr")]
use crate::vipr_bridge;
use crate::{self as search, commit, pure_lp, root};

pub(super) fn handle_root_stopped(
    env: super::RootOutcomeEnv<'_>,
    st: super::RootOutcomeState,
    mut acct: super::RootOutcomeAccounting,
    stopped: super::RootStoppedFields,
    observer: &mut dyn search::SearchObserver,
) -> Result<super::super::ControlledSliceResult, search::SearchError> {
    let super::RootOutcomeEnv {
        #[cfg(feature = "vipr")]
        prob,
        active_level,
        mode,
        table_retention,
        mip_policy,
        root_policy,
        cert_pol,
        cancel,
    } = env;
    let super::RootOutcomeState {
        ctx_arc,
        mut input,
        fixings_table,
        initial_postsolve,
        carried_pseudocost_table,
        carried_orig_fixings,
        initial_incumbent,
        mut prior_metrics,
    } = st;
    let super::RootStoppedFields {
        reason,
        best_dual_bound,
        incumbent,
        root_reduced_costs,
        suspended,
        candidate_ray,
    } = stopped;
    let global_clock = &mut acct.global_clock;
    let global_metrics = &mut acct.global_metrics;
    let heur_scheduler = &mut acct.heur_scheduler;
    let heur_delta = &mut acct.heur_delta;
    #[cfg(feature = "vipr")]
    let mut vipr_recorder = acct.vipr_recorder;
    let merged_inc = commit::merge_inc(initial_incumbent, incumbent);
    let final_inc = if mode == super::super::SolvePhaseMode::Full
        && !matches!(
            reason,
            clock::StopReason::WorkLimit | clock::StopReason::Cancelled
        ) {
        let sol_count = u32::from(merged_inc.is_some());
        commit::polish::maybe_run_polish(commit::polish::PolishCallContext {
            ctx: &ctx_arc,
            mip_policy: root_policy,
            current_incumbent: merged_inc,
            held_limits: &input.exact_held,
            best_dual: best_dual_bound.as_ref(),
            global_metrics,
            solutions_found: sol_count,
            global_clock,
            heur_scheduler,
            heur_delta,
            cancel,
            observer,
        })
    } else {
        merged_inc
    };
    let root_lazy_frac = ctx_arc
        .problems
        .original_problem
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);
    let gap_closed = !root_lazy_frac
        && match (&best_dual_bound, &final_inc) {
            (Some(lb), Some(inc)) => *lb >= inc.point.objective,
            _ => false,
        };
    let resumable = if mode != super::super::SolvePhaseMode::Full && !gap_closed {
        suspended.map(|mut susp| {
            susp.incumbent = commit::merge_inc(susp.incumbent, final_inc.clone());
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
                input.clone_state.carried_basis = Some(bas.clone());
            }
            metrics_merge::merge_into_metrics(&mut prior_metrics, global_metrics);
            super::super::ResumableBlockState::RootStage(Box::new(
                super::super::ResumableRootStageState {
                    suspended: *susp,
                    prior_metrics,
                    prior_heur: heur_scheduler.clone(),
                },
            ))
        })
    } else {
        None
    };
    let inf_or_unb_ray = if final_inc.is_none()
        && resumable.is_none()
        && reason != clock::StopReason::Cancelled
        && let Some(ray) = candidate_ray
    {
        let held_ids: Vec<problem::objective::LevelId> =
            input.held_limits.iter().map(|h| h.level()).collect();
        let mut ray_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let orig = pure_lp::ray::original_ray_at_with_held_levels(
            Some(ray),
            &ctx_arc.problems.original_problem,
            active_level,
            proof::HeldLevels::Only(&held_ids),
            None,
            (mip_policy, cancel),
            &mut ray_clock,
        );
        global_clock.merge_deltas([ray_clock.take_delta()]);
        orig?.ok()
    } else {
        None
    };
    root_helpers::finalize_root_stop_result(
        root_helpers::RootStopPayload {
            active_level,
            outcome: records::RootStopOutcomeState {
                reason,
                best_dual_bound,
                final_inc,
                infeasible_or_unbounded_ray: inf_or_unb_ray,
                root_reduced_costs,
            },
            carryover: records::RootStopCarryover {
                initial_postsolve,
                table_retention,
                carried_pseudocost_table,
                carried_orig_fixings,
            },
            resumable,
            cert: records::RootStopCert {
                cert_pol,
                #[cfg(feature = "vipr")]
                prob,
                #[cfg(feature = "vipr")]
                mip_policy,
                #[cfg(feature = "vipr")]
                vipr_recorder: vipr_recorder
                    .as_mut()
                    .and_then(vipr_bridge::TreeViprState::as_active_mut),
                #[cfg(not(feature = "vipr"))]
                _marker: std::marker::PhantomData,
            },
        },
        ctx_arc,
        input.clone_state,
        &fixings_table,
        root_helpers::RootStopAccounting {
            global_metrics: acct.global_metrics,
            heur_delta: acct.heur_delta,
            global_clock: acct.global_clock,
        },
    )
}

pub(super) fn handle_root_init_ready(
    env: super::RootOutcomeEnv<'_>,
    st: super::RootOutcomeState,
    acct: super::RootOutcomeAccounting,
    ready: Box<root::RootReadyState>,
) -> Result<super::super::ControlledSliceResult, search::SearchError> {
    let super::RootOutcomeEnv {
        #[cfg(feature = "vipr")]
        prob,
        active_level,
        table_retention,
        #[cfg(feature = "vipr")]
        mip_policy,
        cert_pol,
        ..
    } = env;
    let super::RootOutcomeState {
        ctx_arc,
        input,
        fixings_table,
        initial_postsolve,
        carried_pseudocost_table,
        carried_orig_fixings,
        mut prior_metrics,
        ..
    } = st;
    let global_metrics = acct.global_metrics;
    let heur_scheduler = acct.heur_scheduler;
    let heur_delta = acct.heur_delta;
    let global_clock = acct.global_clock;
    #[cfg(feature = "vipr")]
    let mut vipr_recorder = acct.vipr_recorder;
    let root_lazy_frac = ctx_arc
        .problems
        .original_problem
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);
    let gap_closed = !root_lazy_frac
        && match (&ready.bounds.best_dual_bound, &ready.bounds.incumbent) {
            (Some(lb), Some(inc)) => *lb >= inc.point.objective,
            _ => false,
        };
    let best_dual_bound = ready.bounds.best_dual_bound.clone();
    let final_inc = ready.bounds.incumbent.clone();
    let root_reduced_costs = if gap_closed {
        ready.model.root_reduced_costs.clone()
    } else {
        None
    };
    let resumable = if !gap_closed {
        metrics_merge::merge_into_metrics(&mut prior_metrics, &global_metrics);
        Some(super::super::ResumableBlockState::ReadyForTree(Box::new(
            super::super::ResumableReadyState {
                ready: *ready,
                prior_metrics,
                prior_heur: heur_scheduler,
            },
        )))
    } else {
        None
    };
    root_helpers::finalize_root_stop_result(
        root_helpers::RootStopPayload {
            active_level,
            outcome: records::RootStopOutcomeState {
                reason: clock::StopReason::WorkLimit,
                best_dual_bound,
                final_inc,
                infeasible_or_unbounded_ray: None,
                root_reduced_costs,
            },
            carryover: records::RootStopCarryover {
                initial_postsolve,
                table_retention,
                carried_pseudocost_table,
                carried_orig_fixings,
            },
            resumable,
            cert: records::RootStopCert {
                cert_pol,
                #[cfg(feature = "vipr")]
                prob,
                #[cfg(feature = "vipr")]
                mip_policy,
                #[cfg(feature = "vipr")]
                vipr_recorder: vipr_recorder
                    .as_mut()
                    .and_then(vipr_bridge::TreeViprState::as_active_mut),
                #[cfg(not(feature = "vipr"))]
                _marker: std::marker::PhantomData,
            },
        },
        ctx_arc,
        input.clone_state,
        &fixings_table,
        root_helpers::RootStopAccounting {
            global_metrics,
            heur_delta,
            global_clock,
        },
    )
}
