//! Terminal and suspended Node 0 outcome handlers for single-level solves.

use std::sync::Arc;

use milp_core::{clock, problem, proof, space};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{cert_policy, metrics};
use milp_model::policy;
use milp_presolve::postsolve;

use super::metrics_merge;
use super::records;
use super::root_helpers;
use super::slice_policy;
use crate::branch::{self, reduced_costs, state};
#[cfg(feature = "vipr")]
use crate::vipr_bridge;
use crate::{self as search, commit, pure_lp, restart, root};

pub(super) struct RootOutcomeEnv<'a> {
    #[cfg(feature = "vipr")]
    pub(super) prob: &'a Arc<problem::Problem>,
    pub(super) active_level: problem::objective::LevelId,
    pub(super) mode: super::SolvePhaseMode,
    pub(super) table_retention: restart::finalize::TableRetention,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) root_policy: &'a policy::MipPolicy,
    pub(super) cert_pol: cert_policy::CertificationPolicy,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

pub(super) struct RootOutcomeState {
    pub(super) ctx_arc: Arc<state::LevelContext>,
    pub(super) input: super::SingleLevelInput,
    pub(super) fixings_table: reduced_costs::GlobalFixingTable,
    pub(super) initial_postsolve: Arc<postsolve::Postsolve>,
    pub(super) carried_pseudocost_table: Option<Arc<branch::PseudocostTable>>,
    pub(super) carried_orig_fixings: Vec<reduced_costs::GlobalFixing>,
    pub(super) initial_incumbent: Option<search::IncumbentRecord>,
    pub(super) prior_metrics: metrics::Metrics,
}

pub(super) struct RootOutcomeAccounting {
    pub(super) global_clock: clock::GlobalClock,
    pub(super) global_metrics: metrics::Metrics,
    pub(super) heur_scheduler: heur::scheduler::HeurScheduler,
    pub(super) heur_delta: heur::scheduler::SchedulerDelta,
    #[cfg(feature = "vipr")]
    pub(super) vipr_recorder: Option<vipr_bridge::TreeViprState>,
}

pub(super) struct RootStoppedFields {
    pub(super) reason: clock::StopReason,
    pub(super) best_dual_bound: Option<number::Rational>,
    pub(super) incumbent: Option<search::IncumbentRecord>,
    pub(super) root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    pub(super) suspended: Option<Box<root::SuspendedRootStage>>,
    pub(super) candidate_ray: Option<proof::Ray>,
}

pub(super) fn handle_root_infeasible(
    env: RootOutcomeEnv<'_>,
    st: RootOutcomeState,
    acct: RootOutcomeAccounting,
) -> Result<super::ControlledSliceResult, search::SearchError> {
    let RootOutcomeEnv {
        #[cfg(feature = "vipr")]
        prob,
        active_level,
        #[cfg(feature = "vipr")]
        mip_policy,
        cert_pol,
        ..
    } = env;
    let input = st.input;
    let global_metrics = acct.global_metrics;
    let heur_delta = acct.heur_delta;
    #[cfg(feature = "vipr")]
    let (mut vipr_recorder, mut global_clock) = (acct.vipr_recorder, acct.global_clock);
    #[cfg(not(feature = "vipr"))]
    let global_clock = acct.global_clock;
    #[cfg(feature = "vipr")]
    let (vipr_proof, vipr_status) = vipr_bridge::emit_root_vipr_opt(
        vipr_recorder
            .as_mut()
            .and_then(vipr_bridge::TreeViprState::as_active_mut),
        prob,
        active_level,
        mip_policy,
        None,
        &mut global_clock,
    )?;
    #[cfg(not(feature = "vipr"))]
    let vipr_status = if cert_pol.emit_vipr_certificate {
        crate::ViprStatus::NotProven
    } else {
        crate::ViprStatus::NotRequested
    };
    let mut res = restart::finalize::finalize_early_result(
        active_level,
        search::SolveStatus::Infeasible,
        input,
        heur_delta,
        global_metrics,
        &global_clock,
        cert_pol,
    );
    res.cert.vipr_status = vipr_status;
    #[cfg(feature = "vipr")]
    {
        res.cert.vipr_proof = vipr_proof;
    }
    Ok(super::ControlledSliceResult {
        result: res,
        resumable: None,
    })
}

pub(super) fn handle_root_unbounded(
    env: RootOutcomeEnv<'_>,
    st: RootOutcomeState,
    mut acct: RootOutcomeAccounting,
    ray: Option<proof::Ray>,
    incumbent: Option<search::IncumbentRecord>,
) -> Result<super::ControlledSliceResult, search::SearchError> {
    let active_level = env.active_level;
    let mip_policy = env.mip_policy;
    let cert_pol = env.cert_pol;
    let cancel = env.cancel;
    let ctx_arc = st.ctx_arc;
    let input = st.input;
    let fixings_table = st.fixings_table;
    let initial_incumbent = st.initial_incumbent;
    let global_clock = &mut acct.global_clock;
    let global_metrics = acct.global_metrics;
    let heur_delta = acct.heur_delta;
    let final_inc = commit::merge_inc(initial_incumbent, incumbent);
    let orig_prob = &ctx_arc.problems.original_problem;
    let base_pt = final_inc.as_ref().map(|inc| inc.point.values.as_slice());
    let held_ids: Vec<problem::objective::LevelId> =
        input.held_limits.iter().map(|h| h.level()).collect();
    // The root's ray lives in the presolved columns; the result's in this block's.
    // Without one verified at a feasible point (or indicator/lazy-free linear
    // ray), the level never claims unboundedness.
    let mut ray_clock =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let ray = pure_lp::ray::original_ray_at_with_held_levels(
        ray,
        orig_prob,
        active_level,
        proof::HeldLevels::Only(&held_ids),
        base_pt,
        (mip_policy, cancel),
        &mut ray_clock,
    );
    global_clock.merge_deltas([ray_clock.take_delta()]);
    let ray = ray?;
    let valid_at_orig =
        base_pt.is_some() || !search::recession::has_unfixed_indicators_or_families(orig_prob);
    let (status, verified_ray) = match ray {
        Ok(r) if final_inc.is_some() && valid_at_orig => (search::SolveStatus::Unbounded, Some(r)),
        Ok(r) if final_inc.is_none() => (search::SolveStatus::InfeasibleOrUnbounded, Some(r)),
        Ok(_) => (
            commit::strict_anytime_stop_status(final_inc.as_ref(), clock::StopReason::Fault),
            None,
        ),
        Err(reason) => (
            commit::strict_anytime_stop_status(final_inc.as_ref(), reason),
            None,
        ),
    };
    Ok(super::ControlledSliceResult {
        result: super::SingleLevelResult {
            outcome: search::LevelOutcome {
                level: active_level,
                status,
                best_dual_bound: None,
                best_incumbent: final_inc.as_ref().map(|i| i.point.objective.clone()),
                hold_state: search::HoldState::None,
                nodes_explored: global_metrics.nodes_processed().max(1),
                work_spent_sub_ticks: global_clock.level_sub_ticks(),
                incumbent_trail: search::IncumbentTrail::default(),
            },
            incumbent: final_inc,
            ray: verified_ray,
            optimality: None,
            carryover: records::LevelCarryover {
                final_basis: input.clone_state.carried_basis,
                surviving_cuts: input.clone_state.carried_cuts,
                surviving_clauses: input.clone_state.carried_clauses,
                surviving_fixings: fixings_table.active_slice(active_level, None),
                surviving_pseudocosts: input.clone_state.carried_pseudocosts,
                root_postsolve: None,
                root_reduced_costs: None,
                cached_reduced: None,
            },
            heur_delta,
            telemetry: records::LevelTelemetry {
                metrics: global_metrics,
                cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                cumulative_stats: global_clock.cumulative_stats(),
            },
            cert: records::LevelCertResult {
                vipr_status: if cert_pol.emit_vipr_certificate {
                    crate::ViprStatus::NotProven
                } else {
                    crate::ViprStatus::NotRequested
                },
                #[cfg(feature = "vipr")]
                vipr_proof: None,
            },
        },
        resumable: None,
    })
}

pub(super) fn handle_root_optimal(
    env: RootOutcomeEnv<'_>,
    st: RootOutcomeState,
    mut acct: RootOutcomeAccounting,
    incumbent: search::IncumbentRecord,
    dual_bound: number::Rational,
    root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    observer: &mut dyn search::SearchObserver,
) -> Result<super::ControlledSliceResult, search::SearchError> {
    let RootOutcomeEnv {
        #[cfg(feature = "vipr")]
        prob,
        active_level,
        table_retention,
        #[cfg(feature = "vipr")]
        mip_policy,
        root_policy,
        #[cfg(not(feature = "vipr"))]
        cert_pol,
        cancel,
        ..
    } = env;
    let RootOutcomeState {
        ctx_arc,
        input,
        fixings_table,
        initial_postsolve,
        carried_pseudocost_table,
        carried_orig_fixings,
        ..
    } = st;
    let global_clock = &mut acct.global_clock;
    let global_metrics = &mut acct.global_metrics;
    let heur_scheduler = &mut acct.heur_scheduler;
    let heur_delta = &mut acct.heur_delta;
    #[cfg(feature = "vipr")]
    let mut vipr_recorder = acct.vipr_recorder;
    search::report_dual_bound(
        observer,
        active_level,
        Some(&dual_bound),
        Some(&incumbent.point.objective),
        global_clock.cumulative_sub_ticks(),
    );
    let final_inc = commit::polish::maybe_run_polish(commit::polish::PolishCallContext {
        ctx: &ctx_arc,
        mip_policy: root_policy,
        current_incumbent: Some(incumbent),
        held_limits: &input.exact_held,
        best_dual: Some(&dual_bound),
        global_metrics,
        solutions_found: 1,
        global_clock,
        heur_scheduler,
        heur_delta,
        cancel,
        observer,
    });
    let opt_w = final_inc.as_ref().and_then(|inc| {
        commit::verify::build_opt_witness(&ctx_arc.problems.original_problem, inc, active_level)
    });
    #[cfg(feature = "vipr")]
    let (vipr_proof, vipr_status) = vipr_bridge::emit_root_vipr_opt(
        vipr_recorder
            .as_mut()
            .and_then(vipr_bridge::TreeViprState::as_active_mut),
        prob,
        active_level,
        mip_policy,
        final_inc.as_ref(),
        &mut *global_clock,
    )?;
    #[cfg(not(feature = "vipr"))]
    let vipr_status = if cert_pol.emit_vipr_certificate {
        crate::ViprStatus::NotProven
    } else {
        crate::ViprStatus::NotRequested
    };
    let inc_obj = final_inc.as_ref().map(|i| i.point.objective.clone());
    let keep_reduced =
        slice_policy::retain_tables(table_retention, &ctx_arc, &carried_orig_fixings);
    let surviving = records::select_surviving_tables(
        keep_reduced,
        input.clone_state,
        &fixings_table,
        active_level,
    );
    let cached_reduced = Some(super::CachedReducedState {
        ctx: ctx_arc,
        pseudocost_table: keep_reduced.then_some(carried_pseudocost_table).flatten(),
        orig_fixings: if keep_reduced {
            carried_orig_fixings
        } else {
            Vec::new()
        },
    });
    Ok(super::ControlledSliceResult {
        result: super::SingleLevelResult {
            outcome: search::LevelOutcome {
                level: active_level,
                status: search::SolveStatus::Optimal,
                best_dual_bound: inc_obj.clone().or(Some(dual_bound)),
                best_incumbent: inc_obj,
                hold_state: search::HoldState::None,
                nodes_explored: global_metrics.nodes_processed().max(1),
                work_spent_sub_ticks: global_clock.level_sub_ticks(),
                incumbent_trail: search::IncumbentTrail::default(),
            },
            incumbent: final_inc,
            ray: None,
            optimality: opt_w,
            carryover: records::LevelCarryover {
                final_basis: surviving.final_basis,
                surviving_cuts: surviving.surviving_cuts,
                surviving_clauses: surviving.surviving_clauses,
                surviving_fixings: surviving.surviving_fixings,
                surviving_pseudocosts: surviving.surviving_pseudocosts,
                root_postsolve: Some(initial_postsolve),
                root_reduced_costs,
                cached_reduced,
            },
            heur_delta: acct.heur_delta,
            telemetry: records::LevelTelemetry {
                cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                cumulative_stats: global_clock.cumulative_stats(),
                metrics: acct.global_metrics,
            },
            cert: records::LevelCertResult {
                vipr_status,
                #[cfg(feature = "vipr")]
                vipr_proof,
            },
        },
        resumable: None,
    })
}

pub(super) fn handle_root_stopped(
    env: RootOutcomeEnv<'_>,
    st: RootOutcomeState,
    mut acct: RootOutcomeAccounting,
    stopped: RootStoppedFields,
    observer: &mut dyn search::SearchObserver,
) -> Result<super::ControlledSliceResult, search::SearchError> {
    let RootOutcomeEnv {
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
    let RootOutcomeState {
        ctx_arc,
        mut input,
        fixings_table,
        initial_postsolve,
        carried_pseudocost_table,
        carried_orig_fixings,
        initial_incumbent,
        mut prior_metrics,
    } = st;
    let RootStoppedFields {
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
    let final_inc = if mode == super::SolvePhaseMode::Full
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
    let resumable = if mode != super::SolvePhaseMode::Full && !gap_closed {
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
            super::ResumableBlockState::RootStage(Box::new(super::ResumableRootStageState {
                suspended: *susp,
                prior_metrics,
                prior_heur: heur_scheduler.clone(),
            }))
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
    env: RootOutcomeEnv<'_>,
    st: RootOutcomeState,
    acct: RootOutcomeAccounting,
    ready: Box<root::RootReadyState>,
) -> Result<super::ControlledSliceResult, search::SearchError> {
    let RootOutcomeEnv {
        #[cfg(feature = "vipr")]
        prob,
        active_level,
        table_retention,
        #[cfg(feature = "vipr")]
        mip_policy,
        cert_pol,
        ..
    } = env;
    let RootOutcomeState {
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
        Some(super::ResumableBlockState::ReadyForTree(Box::new(
            super::ResumableReadyState {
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
