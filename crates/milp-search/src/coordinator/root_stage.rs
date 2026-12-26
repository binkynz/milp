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

/// How the level's root stage starts: afresh, or where an earlier slice suspended it.
struct RootStart {
    resume: Option<Box<root::SuspendedRootStage>>,
    prior_metrics: metrics::Metrics,
    incumbent: Option<search::IncumbentRecord>,
}

pub(super) fn run_root_stage_or_resume(
    env: RootStageExecEnv<'_>,
    mut inputs: RootStageInputs,
    mut acct: RootStageAccounting,
    observer: &mut dyn search::SearchObserver,
) -> Result<RootStageDispatch, search::SearchError> {
    let mut start = match inputs.resumable.take() {
        Some(super::ResumableBlockState::ReadyForTree(ready_state)) => {
            return Ok(resume_ready_root(*ready_state, inputs, acct));
        }
        Some(super::ResumableBlockState::RootStage(root_state)) => RootStart {
            incumbent: commit::merge_inc(
                inputs.input.clone_state.carried_incumbent.take(),
                root_state.suspended.incumbent.clone(),
            ),
            resume: Some(Box::new(root_state.suspended)),
            prior_metrics: root_state.prior_metrics,
        },
        _ => RootStart {
            incumbent: verify_start_incumbent(&env, &mut inputs, &mut acct, observer),
            resume: None,
            prior_metrics: metrics::Metrics::new(),
        },
    };
    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(env.mip_policy, &acct.global_clock, env.cancel)
    {
        return Ok(RootStageDispatch::Finished(Box::new(stop_before_root(
            &env, inputs, acct, start, reason,
        ))));
    }

    let root_policy = match env.mode {
        super::SolvePhaseMode::Full | super::SolvePhaseMode::TreeQuantum => *env.mip_policy,
        super::SolvePhaseMode::RootInit => slice_policy::root_init_policy(env.mip_policy),
    };
    let root_out = run_root(
        &env,
        &root_policy,
        &mut inputs,
        &mut acct,
        &mut start,
        observer,
    )?;
    let outcome_env = root_outcomes::RootOutcomeEnv {
        #[cfg(feature = "vipr")]
        prob: env.prob,
        active_level: env.active_level,
        mode: env.mode,
        table_retention: env.table_retention,
        mip_policy: env.mip_policy,
        root_policy: &root_policy,
        cert_pol: env.cert_pol,
        cancel: env.cancel,
    };
    let outcome_state = root_outcomes::RootOutcomeState {
        ctx_arc: inputs.ctx_arc,
        input: inputs.input,
        fixings_table: inputs.fixings_table,
        initial_postsolve: inputs.initial_postsolve,
        carried_pseudocost_table: inputs.carried_pseudocost_table,
        carried_orig_fixings: inputs.carried_orig_fixings,
        initial_incumbent: start.incumbent,
        prior_metrics: start.prior_metrics,
    };
    let outcome_acct = root_outcomes::RootOutcomeAccounting {
        global_clock: acct.global_clock,
        global_metrics: acct.global_metrics,
        heur_scheduler: acct.heur_scheduler,
        heur_delta: acct.heur_delta,
        #[cfg(feature = "vipr")]
        vipr_recorder: acct.vipr_recorder,
    };
    dispatch_root_outcome(root_out, outcome_env, outcome_state, outcome_acct, observer)
}

/// Enters the tree from a root completed by an earlier slice, adopting the incumbent carried in
/// since.
fn resume_ready_root(
    ready_state: super::ResumableReadyState,
    mut inputs: RootStageInputs,
    acct: RootStageAccounting,
) -> RootStageDispatch {
    let super::ResumableReadyState {
        mut ready,
        prior_metrics,
        prior_heur,
    } = ready_state;
    ready.bounds.incumbent = commit::merge_inc(
        inputs.input.clone_state.carried_incumbent.take(),
        ready.bounds.incumbent,
    );
    RootStageDispatch::Ready(Box::new(ReadyForTreeData {
        ready,
        context: ReadyContext {
            ctx_arc: inputs.ctx_arc,
            input: inputs.input,
            fixings_table: inputs.fixings_table,
            initial_postsolve: inputs.initial_postsolve,
            carried_pseudocost_table: inputs.carried_pseudocost_table,
            carried_orig_fixings: inputs.carried_orig_fixings,
        },
        accounting: ReadyAccounting {
            prior_metrics,
            prior_heur,
            global_clock: acct.global_clock,
            global_metrics: acct.global_metrics,
            heur_scheduler: acct.heur_scheduler,
            heur_delta: acct.heur_delta,
            #[cfg(feature = "vipr")]
            vipr_recorder: acct.vipr_recorder,
        },
    }))
}

/// Verifies the carried incumbent and warm-start points of a fresh root and announces the best.
fn verify_start_incumbent(
    env: &RootStageExecEnv<'_>,
    inputs: &mut RootStageInputs,
    acct: &mut RootStageAccounting,
    observer: &mut dyn search::SearchObserver,
) -> Option<search::IncumbentRecord> {
    let inc = commit::verify::verify_carried_or_warm_incumbent(
        &inputs.ctx_arc,
        env.mip_policy,
        commit::verify::StartOffers {
            carried: inputs.input.clone_state.carried_incumbent.take(),
            warm_starts: &inputs.input.warm_start_points,
            discovery: search::Discovery::new(
                heur::ExecutionStage::PreLp,
                metrics::Phase::RootHeuristics,
                acct.global_clock.cumulative_sub_ticks(),
            ),
        },
        &inputs.input.exact_held,
        env.cancel,
        &mut acct.pre_clk,
    );
    acct.global_clock.absorb(&mut acct.pre_clk);
    if let Some(ref inc_rec) = inc {
        observer.on_event(&search::SearchEvent::IncumbentAccepted {
            level: env.active_level,
            objective: inc_rec.point.objective.clone(),
            source: inc_rec.point.source,
            cumulative_sub_ticks: acct.global_clock.cumulative_sub_ticks(),
        });
    }

    inc
}

/// Result of a slice whose budget ran out before Node 0 could run or resume.
fn stop_before_root(
    env: &RootStageExecEnv<'_>,
    inputs: RootStageInputs,
    acct: RootStageAccounting,
    start: RootStart,
    reason: clock::StopReason,
) -> super::ControlledSliceResult {
    let inc_obj = start.incumbent.as_ref().map(|i| i.point.objective.clone());
    let carryover = records::RootStopCarryover {
        initial_postsolve: inputs.initial_postsolve,
        table_retention: env.table_retention,
        carried_pseudocost_table: inputs.carried_pseudocost_table,
        carried_orig_fixings: inputs.carried_orig_fixings,
    }
    .into_level_carryover(
        inputs.ctx_arc,
        inputs.input.clone_state,
        &inputs.fixings_table,
        env.active_level,
    );
    let RootStart {
        resume,
        prior_metrics,
        incumbent,
    } = start;
    let prior_heur = acct.heur_scheduler;
    let resumable = resume.map(|suspended| {
        super::ResumableBlockState::RootStage(Box::new(super::ResumableRootStageState {
            suspended: *suspended,
            prior_metrics,
            prior_heur,
        }))
    });

    super::ControlledSliceResult {
        result: super::SingleLevelResult {
            outcome: records::unheld_outcome(
                env.active_level,
                commit::strict_anytime_stop_status(incumbent.as_ref(), reason),
                None,
                inc_obj,
                0,
                &acct.global_clock,
            ),
            incumbent,
            ray: None,
            optimality: None,
            carryover,
            heur_delta: acct.heur_delta,
            telemetry: records::LevelTelemetry::without_closes(
                acct.global_metrics,
                &acct.global_clock,
            ),
            cert: records::LevelCertResult::unproven(env.cert_pol),
        },
        resumable,
    }
}

/// Runs Node 0 under `root_policy`, deferring or suspending the cut loop as the slice mode asks.
fn run_root(
    env: &RootStageExecEnv<'_>,
    root_policy: &policy::MipPolicy,
    inputs: &mut RootStageInputs,
    acct: &mut RootStageAccounting,
    start: &mut RootStart,
    observer: &mut dyn search::SearchObserver,
) -> Result<root::RootStageOutcome, search::SearchError> {
    let mip_policy = env.mip_policy;
    let cut_schedule = if env.mode == super::SolvePhaseMode::RootInit
        && mip_policy.cuts.enabled.is_on()
        && !env.cert_pol.require_certified_cuts
        && mip_policy.cuts.root_rounds.get() > 0
        && mip_policy.search.cut_loop.adaptive_root_pass_base.get() > 0
    {
        root::RootCutSchedule::DeferToNextSlice
    } else if env.mode == super::SolvePhaseMode::TreeQuantum {
        root::RootCutSchedule::RunInStage3Resumable
    } else {
        root::RootCutSchedule::RunInStage3
    };
    let input = &mut inputs.input;
    let held_level_ids: Vec<problem::objective::LevelId> =
        input.held_limits.iter().map(|h| h.level()).collect();
    root::run_root_stage(
        root::RootStageRequest {
            ctx: &inputs.ctx_arc,
            mip_policy: root_policy,
            execution: env.execution,
            carried_incumbent: start.incumbent.clone(),
            exact_held: &input.exact_held,
            held_levels: proof::HeldLevels::Only(&held_level_ids),
            cancel: env.cancel,
            state: root::types::RootStageResume {
                warm_basis: warm::WarmBasis::first_of(
                    input.projected_basis.as_ref(),
                    input.clone_state.carried_basis.as_ref(),
                ),
                resume: start.resume.take(),
                prior_root_lp_sub_ticks: start
                    .prior_metrics
                    .phase_sub_ticks(metrics::Phase::RootLp),
                prior_lp_cost: start.prior_metrics.lp_cost(),
            },
            schedule: root::types::RootStageSchedule {
                cut_schedule,
                pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
            },
        },
        root::RootStageTargets {
            cut_pool: &mut input.clone_state.carried_cuts,
            fixings: &mut inputs.fixings_table,
            global_clock: &mut acct.global_clock,
            global_metrics: &mut acct.global_metrics,
            heur_scheduler: &mut acct.heur_scheduler,
            heur_delta: &mut acct.heur_delta,
            observer,
        },
    )
}

/// Finishes the level from a terminal or stopped root outcome, or hands a ready root to the tree.
fn dispatch_root_outcome(
    root_out: root::RootStageOutcome,
    env: root_outcomes::RootOutcomeEnv<'_>,
    st: root_outcomes::RootOutcomeState,
    acct: root_outcomes::RootOutcomeAccounting,
    observer: &mut dyn search::SearchObserver,
) -> Result<RootStageDispatch, search::SearchError> {
    let finished = match root_out {
        root::RootStageOutcome::Infeasible => root_outcomes::handle_root_infeasible(env, st, acct)?,
        root::RootStageOutcome::Unbounded { ray, incumbent } => {
            root_outcomes::handle_root_unbounded(env, st, acct, ray, incumbent)?
        }
        root::RootStageOutcome::Optimal {
            incumbent,
            dual_bound,
            root_reduced_costs,
        } => root_outcomes::handle_root_optimal(
            env,
            st,
            acct,
            incumbent,
            dual_bound,
            root_reduced_costs,
            observer,
        )?,
        root::RootStageOutcome::Stopped {
            reason,
            best_dual_bound,
            incumbent,
            root_reduced_costs,
            suspended,
            candidate_ray,
        } => root_outcomes::handle_root_stopped(
            env,
            st,
            acct,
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
        root::RootStageOutcome::ReadyForTree(ready)
            if env.mode == super::SolvePhaseMode::RootInit =>
        {
            root_outcomes::handle_root_init_ready(env, st, acct, ready)?
        }
        root::RootStageOutcome::ReadyForTree(ready) => {
            return Ok(RootStageDispatch::Ready(Box::new(ReadyForTreeData {
                ready: *ready,
                context: ReadyContext {
                    ctx_arc: st.ctx_arc,
                    input: st.input,
                    fixings_table: st.fixings_table,
                    initial_postsolve: st.initial_postsolve,
                    carried_pseudocost_table: st.carried_pseudocost_table,
                    carried_orig_fixings: st.carried_orig_fixings,
                },
                accounting: ReadyAccounting {
                    prior_metrics: st.prior_metrics,
                    prior_heur: acct.heur_scheduler.clone(),
                    global_clock: acct.global_clock,
                    global_metrics: acct.global_metrics,
                    heur_scheduler: acct.heur_scheduler,
                    heur_delta: acct.heur_delta,
                    #[cfg(feature = "vipr")]
                    vipr_recorder: acct.vipr_recorder,
                },
            })));
        }
    };

    Ok(RootStageDispatch::Finished(Box::new(finished)))
}
