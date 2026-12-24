//! Node 0 root-stage resume, warm-start verification, and dispatch into tree search.

use std::sync::Arc;

use milp_core::{clock, exec, problem, proof};
use milp_heur as heur;
use milp_model::kernel::{cert_policy, metrics};
use milp_model::policy;
use milp_presolve::postsolve;

use super::records;
use super::root_outcomes;
use super::slice_policy;
use crate::branch::{self, reduced_costs, state};
#[cfg(feature = "vipr")]
use crate::vipr_bridge;
use crate::{self as search, commit, restart, root, warm};

pub(super) struct RootStageExecEnv<'a> {
    #[cfg(feature = "vipr")]
    pub(super) prob: &'a Arc<problem::Problem>,
    pub(super) active_level: problem::objective::LevelId,
    pub(super) mode: super::SolvePhaseMode,
    pub(super) table_retention: restart::finalize::TableRetention,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) cert_pol: cert_policy::CertificationPolicy,
    pub(super) execution: &'a exec::Execution,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

pub(super) struct RootStageInputs {
    pub(super) ctx_arc: Arc<state::LevelContext>,
    pub(super) input: super::SingleLevelInput,
    pub(super) fixings_table: reduced_costs::GlobalFixingTable,
    pub(super) initial_postsolve: Arc<postsolve::Postsolve>,
    pub(super) carried_pseudocost_table: Option<Arc<branch::PseudocostTable>>,
    pub(super) carried_orig_fixings: Vec<reduced_costs::GlobalFixing>,
    pub(super) resumable: Option<super::ResumableBlockState>,
}

pub(super) struct RootStageAccounting {
    pub(super) global_clock: clock::GlobalClock,
    pub(super) global_metrics: metrics::Metrics,
    pub(super) heur_scheduler: heur::scheduler::HeurScheduler,
    pub(super) heur_delta: heur::scheduler::SchedulerDelta,
    pub(super) pre_clk: clock::DetClock,
    #[cfg(feature = "vipr")]
    pub(super) vipr_recorder: Option<vipr_bridge::TreeViprState>,
}

pub(super) struct ReadyContext {
    pub(super) ctx_arc: Arc<state::LevelContext>,
    pub(super) input: super::SingleLevelInput,
    pub(super) fixings_table: reduced_costs::GlobalFixingTable,
    pub(super) initial_postsolve: Arc<postsolve::Postsolve>,
    pub(super) carried_pseudocost_table: Option<Arc<branch::PseudocostTable>>,
    pub(super) carried_orig_fixings: Vec<reduced_costs::GlobalFixing>,
}

pub(super) struct ReadyAccounting {
    pub(super) prior_metrics: metrics::Metrics,
    pub(super) prior_heur: heur::scheduler::HeurScheduler,
    pub(super) global_clock: clock::GlobalClock,
    pub(super) global_metrics: metrics::Metrics,
    pub(super) heur_scheduler: heur::scheduler::HeurScheduler,
    pub(super) heur_delta: heur::scheduler::SchedulerDelta,
    #[cfg(feature = "vipr")]
    pub(super) vipr_recorder: Option<vipr_bridge::TreeViprState>,
}

pub(super) struct ReadyForTreeData {
    pub(super) ready: root::RootReadyState,
    pub(super) context: ReadyContext,
    pub(super) accounting: ReadyAccounting,
}

pub(super) enum RootStageDispatch {
    Finished(Box<super::ControlledSliceResult>),
    Ready(Box<ReadyForTreeData>),
}

pub(super) fn run_root_stage_or_resume(
    env: RootStageExecEnv<'_>,
    inputs: RootStageInputs,
    acct: RootStageAccounting,
    observer: &mut dyn search::SearchObserver,
) -> Result<RootStageDispatch, search::SearchError> {
    let RootStageExecEnv {
        #[cfg(feature = "vipr")]
        prob,
        active_level,
        mode,
        table_retention,
        mip_policy,
        cert_pol,
        execution,
        cancel,
    } = env;
    let RootStageInputs {
        ctx_arc,
        mut input,
        mut fixings_table,
        initial_postsolve,
        carried_pseudocost_table,
        carried_orig_fixings,
        mut resumable,
    } = inputs;
    let RootStageAccounting {
        mut global_clock,
        mut global_metrics,
        mut heur_scheduler,
        mut heur_delta,
        mut pre_clk,
        #[cfg(feature = "vipr")]
        vipr_recorder,
    } = acct;
    let (ready, prior_metrics, prior_heur) = match resumable.take() {
        Some(super::ResumableBlockState::ReadyForTree(mut ready_state)) => {
            ready_state.ready.bounds.incumbent = commit::merge_inc(
                input.clone_state.carried_incumbent.take(),
                ready_state.ready.bounds.incumbent,
            );
            (
                ready_state.ready,
                ready_state.prior_metrics,
                ready_state.prior_heur,
            )
        }
        other_resumable => {
            let (resume_root, prior_metrics, _prior_heur, initial_incumbent) = match other_resumable
            {
                Some(super::ResumableBlockState::RootStage(root_state)) => {
                    let inc = commit::merge_inc(
                        input.clone_state.carried_incumbent.take(),
                        root_state.suspended.incumbent.clone(),
                    );
                    (
                        Some(Box::new(root_state.suspended)),
                        root_state.prior_metrics,
                        root_state.prior_heur,
                        inc,
                    )
                }
                _ => {
                    let inc = commit::verify::verify_carried_or_warm_incumbent(
                        &ctx_arc,
                        mip_policy,
                        commit::verify::StartOffers {
                            carried: input.clone_state.carried_incumbent.take(),
                            warm_starts: &input.warm_start_points,
                            discovery: search::Discovery::new(
                                heur::ExecutionStage::PreLp,
                                metrics::Phase::RootHeuristics,
                                global_clock.cumulative_sub_ticks(),
                            ),
                        },
                        &input.exact_held,
                        cancel,
                        &mut pre_clk,
                    );
                    global_clock.absorb(&mut pre_clk);
                    if let Some(ref inc_rec) = inc {
                        observer.on_event(&search::SearchEvent::IncumbentAccepted {
                            level: active_level,
                            objective: inc_rec.point.objective.clone(),
                            source: inc_rec.point.source,
                            cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                        });
                    }
                    (None, metrics::Metrics::new(), heur_scheduler.clone(), inc)
                }
            };

            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, &global_clock, cancel)
            {
                let status = commit::strict_anytime_stop_status(initial_incumbent.as_ref(), reason);
                let inc_obj = initial_incumbent
                    .as_ref()
                    .map(|i| i.point.objective.clone());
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
                let resumable = resume_root.map(|suspended| {
                    super::ResumableBlockState::RootStage(Box::new(
                        super::ResumableRootStageState {
                            suspended: *suspended,
                            prior_metrics,
                            prior_heur: heur_scheduler.clone(),
                        },
                    ))
                });
                return Ok(RootStageDispatch::Finished(Box::new(
                    super::ControlledSliceResult {
                        result: super::SingleLevelResult {
                            outcome: search::LevelOutcome {
                                level: active_level,
                                status,
                                best_dual_bound: None,
                                best_incumbent: inc_obj,
                                hold_state: search::HoldState::None,
                                nodes_explored: 0,
                                work_spent_sub_ticks: global_clock.level_sub_ticks(),
                                incumbent_trail: search::IncumbentTrail::default(),
                            },
                            incumbent: initial_incumbent,
                            ray: None,
                            optimality: None,
                            carryover: records::LevelCarryover {
                                final_basis: surviving.final_basis,
                                surviving_cuts: surviving.surviving_cuts,
                                carried_below: surviving.carried_below,
                                surviving_clauses: surviving.surviving_clauses,
                                surviving_fixings: surviving.surviving_fixings,
                                surviving_pseudocosts: surviving.surviving_pseudocosts,
                                root_postsolve: Some(Arc::clone(&initial_postsolve)),
                                root_reduced_costs: None,
                                cached_reduced,
                            },
                            heur_delta,
                            telemetry: records::LevelTelemetry {
                                metrics: global_metrics,
                                closes: branch::close_reason::CloseCounts::default(),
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
                        resumable,
                    },
                )));
            }

            let prior_root_lp_sub_ticks = prior_metrics.phase_sub_ticks(metrics::Phase::RootLp);
            let root_policy = match mode {
                super::SolvePhaseMode::Full | super::SolvePhaseMode::TreeQuantum => *mip_policy,
                super::SolvePhaseMode::RootInit => slice_policy::root_init_policy(mip_policy),
            };
            let cut_schedule = if mode == super::SolvePhaseMode::RootInit
                && mip_policy.cuts.enabled.is_on()
                && !cert_pol.require_certified_cuts
                && mip_policy.cuts.root_rounds.get() > 0
                && mip_policy.search.cut_loop.adaptive_root_pass_base.get() > 0
            {
                root::RootCutSchedule::DeferToNextSlice
            } else if mode == super::SolvePhaseMode::TreeQuantum {
                root::RootCutSchedule::RunInStage3Resumable
            } else {
                root::RootCutSchedule::RunInStage3
            };
            let held_level_ids: Vec<problem::objective::LevelId> =
                input.held_limits.iter().map(|h| h.level()).collect();
            let root_out = root::run_root_stage(
                root::RootStageRequest {
                    ctx: &ctx_arc,
                    mip_policy: &root_policy,
                    execution,
                    carried_incumbent: initial_incumbent.clone(),
                    exact_held: &input.exact_held,
                    held_levels: proof::HeldLevels::Only(&held_level_ids),
                    cancel,
                    state: root::types::RootStageResume {
                        warm_basis: warm::WarmBasis::first_of(
                            input.projected_basis.as_ref(),
                            input.clone_state.carried_basis.as_ref(),
                        ),
                        resume: resume_root,
                        prior_root_lp_sub_ticks,
                        prior_lp_cost: prior_metrics.lp_cost(),
                    },
                    schedule: root::types::RootStageSchedule {
                        cut_schedule,
                        pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
                    },
                },
                root::RootStageTargets {
                    cut_pool: &mut input.clone_state.carried_cuts,
                    fixings: &mut fixings_table,
                    global_clock: &mut global_clock,
                    global_metrics: &mut global_metrics,
                    heur_scheduler: &mut heur_scheduler,
                    heur_delta: &mut heur_delta,
                    observer,
                },
            )?;

            let outcome_env = root_outcomes::RootOutcomeEnv {
                #[cfg(feature = "vipr")]
                prob,
                active_level,
                mode,
                table_retention,
                mip_policy,
                root_policy: &root_policy,
                cert_pol,
                cancel,
            };
            let outcome_state = root_outcomes::RootOutcomeState {
                ctx_arc,
                input,
                fixings_table,
                initial_postsolve,
                carried_pseudocost_table,
                carried_orig_fixings,
                initial_incumbent,
                prior_metrics,
            };
            let outcome_acct = root_outcomes::RootOutcomeAccounting {
                global_clock,
                global_metrics,
                heur_scheduler,
                heur_delta,
                #[cfg(feature = "vipr")]
                vipr_recorder,
            };
            match root_out {
                root::RootStageOutcome::Infeasible => {
                    return Ok(RootStageDispatch::Finished(Box::new(
                        root_outcomes::handle_root_infeasible(
                            outcome_env,
                            outcome_state,
                            outcome_acct,
                        )?,
                    )));
                }
                root::RootStageOutcome::Unbounded { ray, incumbent } => {
                    return Ok(RootStageDispatch::Finished(Box::new(
                        root_outcomes::handle_root_unbounded(
                            outcome_env,
                            outcome_state,
                            outcome_acct,
                            ray,
                            incumbent,
                        )?,
                    )));
                }
                root::RootStageOutcome::Optimal {
                    incumbent,
                    dual_bound,
                    root_reduced_costs,
                } => {
                    return Ok(RootStageDispatch::Finished(Box::new(
                        root_outcomes::handle_root_optimal(
                            outcome_env,
                            outcome_state,
                            outcome_acct,
                            incumbent,
                            dual_bound,
                            root_reduced_costs,
                            observer,
                        )?,
                    )));
                }
                root::RootStageOutcome::Stopped {
                    reason,
                    best_dual_bound,
                    incumbent,
                    root_reduced_costs,
                    suspended,
                    candidate_ray,
                } => {
                    return Ok(RootStageDispatch::Finished(Box::new(
                        root_outcomes::handle_root_stopped(
                            outcome_env,
                            outcome_state,
                            outcome_acct,
                            root_outcomes::RootStoppedFields {
                                reason,
                                best_dual_bound,
                                incumbent,
                                root_reduced_costs,
                                suspended,
                                candidate_ray,
                            },
                            observer,
                        )?,
                    )));
                }
                root::RootStageOutcome::ReadyForTree(ready) => {
                    if mode == super::SolvePhaseMode::RootInit {
                        return Ok(RootStageDispatch::Finished(Box::new(
                            root_outcomes::handle_root_init_ready(
                                outcome_env,
                                outcome_state,
                                outcome_acct,
                                ready,
                            )?,
                        )));
                    }
                    return Ok(RootStageDispatch::Ready(Box::new(ReadyForTreeData {
                        ready: *ready,
                        context: ReadyContext {
                            ctx_arc: outcome_state.ctx_arc,
                            input: outcome_state.input,
                            fixings_table: outcome_state.fixings_table,
                            initial_postsolve: outcome_state.initial_postsolve,
                            carried_pseudocost_table: outcome_state.carried_pseudocost_table,
                            carried_orig_fixings: outcome_state.carried_orig_fixings,
                        },
                        accounting: ReadyAccounting {
                            prior_metrics: outcome_state.prior_metrics,
                            prior_heur: outcome_acct.heur_scheduler.clone(),
                            global_clock: outcome_acct.global_clock,
                            global_metrics: outcome_acct.global_metrics,
                            heur_scheduler: outcome_acct.heur_scheduler,
                            heur_delta: outcome_acct.heur_delta,
                            #[cfg(feature = "vipr")]
                            vipr_recorder: outcome_acct.vipr_recorder,
                        },
                    })));
                }
            }
        }
    };

    Ok(RootStageDispatch::Ready(Box::new(ReadyForTreeData {
        ready,
        context: ReadyContext {
            ctx_arc,
            input,
            fixings_table,
            initial_postsolve,
            carried_pseudocost_table,
            carried_orig_fixings,
        },
        accounting: ReadyAccounting {
            prior_metrics,
            prior_heur,
            global_clock,
            global_metrics,
            heur_scheduler,
            heur_delta,
            #[cfg(feature = "vipr")]
            vipr_recorder,
        },
    })))
}
