//! Pure-LP fast path and presolve / reduced-space context preparation for single-level solves.

use std::sync::Arc;

use milp_core::{clock, exec, problem, proof, space};
use milp_heur as heur;
use milp_model::kernel::{cert_policy, conflict, metrics};
use milp_model::policy;
use milp_presolve::{postsolve, record as presolve_record};

use super::records;
use super::root_helpers;
use crate::branch::{self, reduced_costs, state};
#[cfg(feature = "vipr")]
use crate::vipr_bridge;
use crate::{self as search, commit, cut_carry, pure_lp, restart, warm};

pub(super) struct LevelSetupEnv<'a> {
    pub(super) prob: &'a Arc<problem::Problem>,
    pub(super) active_level: problem::objective::LevelId,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) execution: &'a exec::Execution,
    pub(super) cert_pol: cert_policy::CertificationPolicy,
    pub(super) cancel: Option<&'a clock::CancelToken>,
    pub(super) cached_reduced: Option<super::CachedReducedState>,
}

pub(super) struct LevelSetupAccounting<'a> {
    pub(super) global_clock: &'a mut clock::GlobalClock,
    pub(super) global_metrics: &'a mut metrics::Metrics,
    pub(super) heur_scheduler: &'a heur::scheduler::HeurScheduler,
    pub(super) heur_delta: heur::scheduler::SchedulerDelta,
    pub(super) pre_clk: &'a mut clock::DetClock,
    #[cfg(feature = "vipr")]
    pub(super) vipr_recorder: &'a mut Option<vipr_bridge::TreeViprState>,
    pub(super) observer: &'a mut dyn search::SearchObserver,
}

pub(super) struct PreparedContext {
    pub(super) ctx_arc: Arc<state::LevelContext>,
    pub(super) carried_pseudocost_table: Option<Arc<branch::PseudocostTable>>,
    pub(super) carried_orig_fixings: Vec<reduced_costs::GlobalFixing>,
    pub(super) fixings_table: reduced_costs::GlobalFixingTable,
    pub(super) input: super::SingleLevelInput,
    pub(super) heur_delta: heur::scheduler::SchedulerDelta,
}

pub(super) enum SetupOutcome {
    Finished(Box<super::ControlledSliceResult>),
    Ready(Box<PreparedContext>),
}

pub(super) fn run_pure_lp_fast_path(
    input: super::SingleLevelInput,
    env: LevelSetupEnv<'_>,
    global_clock: &mut clock::GlobalClock,
    global_metrics: &mut metrics::Metrics,
    heur_delta: heur::scheduler::SchedulerDelta,
    observer: &mut dyn search::SearchObserver,
) -> Result<super::ControlledSliceResult, search::SearchError> {
    let prob = env.prob;
    let active_level = env.active_level;
    let mip_policy = env.mip_policy;
    let cancel = env.cancel;
    let held_ids: Vec<problem::objective::LevelId> =
        input.held_limits.iter().map(|h| h.level()).collect();
    let lp_res = pure_lp::solve_pure_lp_with_held_levels(
        prob,
        active_level,
        proof::HeldLevels::Only(&held_ids),
        (mip_policy, env.execution),
        warm::WarmBasis::first_of(
            input.projected_basis.as_ref(),
            input.clone_state.carried_basis.as_ref(),
        ),
        (cancel, &mut *global_clock, &mut *global_metrics),
    )?;
    let stopped_by_work_limit = matches!(
        lp_res.outcome.status,
        search::SolveStatus::FeasibleStopped {
            reason: clock::StopReason::WorkLimit
        } | search::SolveStatus::UnsettledStopped {
            reason: clock::StopReason::WorkLimit
        }
    );
    if !stopped_by_work_limit {
        search::report_dual_bound(
            observer,
            active_level,
            lp_res.outcome.best_dual_bound.as_ref(),
            lp_res.incumbent.as_ref().map(|i| &i.point.objective),
            global_clock.cumulative_sub_ticks(),
        );
    }
    if let Some(inc) = lp_res.incumbent.as_ref() {
        commit::announce_incumbent(
            observer,
            active_level,
            inc,
            global_clock.cumulative_sub_ticks(),
        );
    }
    let surviving_cuts = input.clone_state.carried_cuts;
    let surviving_clauses = input.clone_state.carried_clauses;
    let surviving_fixings = input.clone_state.carried_fixings;
    let surviving_pseudocosts = input.clone_state.carried_pseudocosts;
    Ok(super::ControlledSliceResult {
        result: super::SingleLevelResult {
            outcome: lp_res.outcome,
            incumbent: lp_res.incumbent,
            ray: lp_res.ray,
            optimality: lp_res.optimality,
            carryover: records::LevelCarryover {
                final_basis: lp_res.basis,
                surviving_cuts,
                carried_below: 0,
                surviving_clauses,
                surviving_fixings,
                surviving_pseudocosts,
                root_postsolve: Some(Arc::new(
                    postsolve::Postsolve::identity().with_reduced(prob),
                )),
                root_reduced_costs: lp_res.reduced_costs,
                cached_reduced: env.cached_reduced,
            },
            heur_delta,
            telemetry: records::LevelTelemetry {
                metrics: global_metrics.clone(),
                closes: branch::close_reason::CloseCounts::default(),
                cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                cumulative_stats: global_clock.cumulative_stats(),
            },
            cert: records::LevelCertResult {
                vipr_status: crate::ViprStatus::NotRequested,
                #[cfg(feature = "vipr")]
                vipr_proof: None,
            },
        },
        resumable: None,
    })
}

pub(super) fn build_or_reuse_level_ctx(
    mut input: super::SingleLevelInput,
    env: LevelSetupEnv<'_>,
    acct: LevelSetupAccounting<'_>,
) -> Result<SetupOutcome, search::SearchError> {
    let prob = env.prob;
    let active_level = env.active_level;
    let mip_policy = env.mip_policy;
    let cert_pol = env.cert_pol;
    let cancel = env.cancel;
    let global_clock = acct.global_clock;
    let global_metrics = acct.global_metrics;
    let heur_scheduler = acct.heur_scheduler;
    let heur_delta = acct.heur_delta;
    let pre_clk = acct.pre_clk;
    #[cfg(feature = "vipr")]
    let vipr_recorder = acct.vipr_recorder;
    let observer = acct.observer;
    let mut fixings_table = reduced_costs::GlobalFixingTable::new();
    let (ctx_arc, carried_pseudocost_table, carried_orig_fixings) = if let Some(cached) =
        env.cached_reduced
    {
        let _ = fixings_table.merge_fixings(&input.clone_state.carried_fixings);
        (cached.ctx, cached.pseudocost_table, cached.orig_fixings)
    } else {
        observer.on_event(&search::SearchEvent::StageEntered {
            stage: search::DriverStage::Presolve,
            level: active_level,
        });
        let acceptance = if prob.families().is_empty() {
            space::Acceptance::Every
        } else {
            space::Acceptance::Refusing
        };
        let mut presolve_pol = mip_policy.presolve;
        if cert_pol.emit_vipr_certificate {
            presolve_pol.enabled = policy::Switch::Off;
        }
        let (presolve_out, pre_spent) = restart::execute::run_bounded_presolve(
            prob,
            presolve_pol,
            acceptance,
            mip_policy,
            heur_scheduler.ablation_overrides(),
            (&mut *global_clock, &mut *pre_clk),
            cancel,
        )?;
        global_metrics.record_phase(metrics::Phase::Presolve, pre_spent);

        let linear_presolve = state::LinearPresolve::of(&presolve_out);
        let mut level_ctx = match presolve_out {
            presolve_record::Outcome::Infeasible { .. } => {
                #[cfg(feature = "vipr")]
                let (vipr_proof, vipr_status) = vipr_bridge::emit_root_vipr_opt(
                    vipr_recorder
                        .as_mut()
                        .and_then(vipr_bridge::TreeViprState::as_active_mut),
                    prob,
                    active_level,
                    mip_policy,
                    None,
                    &mut *global_clock,
                )?;
                #[cfg(not(feature = "vipr"))]
                let vipr_status = if cert_pol.emit_vipr_certificate {
                    crate::ViprStatus::NotProven
                } else {
                    crate::ViprStatus::NotRequested
                };
                return Ok(SetupOutcome::Finished(Box::new(
                    super::ControlledSliceResult {
                        result: super::SingleLevelResult {
                            outcome: search::LevelOutcome {
                                level: active_level,
                                status: search::SolveStatus::Infeasible,
                                best_dual_bound: None,
                                best_incumbent: None,
                                hold_state: search::HoldState::None,
                                nodes_explored: 0,
                                work_spent_sub_ticks: global_clock.level_sub_ticks(),
                                incumbent_trail: search::IncumbentTrail::default(),
                            },
                            incumbent: None,
                            ray: None,
                            optimality: None,
                            carryover: records::LevelCarryover {
                                final_basis: input.clone_state.carried_basis,
                                surviving_cuts: input.clone_state.carried_cuts,
                                carried_below: input.clone_state.carried_below,
                                surviving_clauses: input.clone_state.carried_clauses,
                                surviving_fixings: input.clone_state.carried_fixings,
                                surviving_pseudocosts: input.clone_state.carried_pseudocosts,
                                root_postsolve: None,
                                root_reduced_costs: None,
                                cached_reduced: None,
                            },
                            heur_delta,
                            telemetry: records::LevelTelemetry {
                                metrics: global_metrics.clone(),
                                closes: branch::close_reason::CloseCounts::default(),
                                cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                                cumulative_stats: global_clock.cumulative_stats(),
                            },
                            cert: records::LevelCertResult {
                                vipr_status,
                                #[cfg(feature = "vipr")]
                                vipr_proof,
                            },
                        },
                        resumable: None,
                    },
                )));
            }
            presolve_record::Outcome::Reduced(reduced) => restart::root_restart::build_level_ctx(
                Arc::new(reduced.problem),
                Arc::clone(prob),
                reduced.postsolve,
                reduced.structure,
                active_level.slot(),
            )?,
            presolve_record::Outcome::Stopped(stopped) => restart::root_restart::build_level_ctx(
                Arc::new(stopped.partial.problem),
                Arc::clone(prob),
                stopped.partial.postsolve,
                stopped.partial.structure,
                active_level.slot(),
            )?,
            presolve_record::Outcome::Unchanged {
                postsolve: ps,
                structure: st,
                ..
            } => restart::root_restart::build_level_ctx(
                Arc::clone(prob),
                Arc::clone(prob),
                *ps,
                *st,
                active_level.slot(),
            )?,
        }
        .with_linear_presolve(linear_presolve);

        if cert_pol.permits_symmetry(mip_policy.symmetry.enabled)
            && mip_policy.symmetry.trigger == policy::SymmetryTrigger::Root
            && matches!(
                search::check_budget(mip_policy, global_clock, cancel),
                clock::CheckOutcome::Continue
            )
        {
            let rem_sym = search::remaining_work_sub_ticks(mip_policy, global_clock);
            let sym_det = records::run_bounded_symmetry(
                &level_ctx.problems.problem,
                mip_policy,
                rem_sym,
                cancel,
                &mut *pre_clk,
            )?;
            let sd = pre_clk.take_delta();
            global_metrics.record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
            global_clock.merge_deltas([sd]);
            if !sym_det.propagator.is_empty() {
                level_ctx.symmetry = Some(Arc::new(sym_det.propagator));
            }
        }

        let built_ctx = Arc::new(level_ctx);
        input.projected_basis = match input.projected_basis.take() {
            Some(carried) => Some(
                warm::crush(&carried, &built_ctx.problems.postsolve, &mut *pre_clk)
                    .map_err(|detail| search::SearchError::Invariant { detail })?,
            ),
            None => None,
        };
        cut_carry::lower_carried(
            &mut input.clone_state,
            &built_ctx.problems.postsolve,
            cert_pol,
            usize::try_from(mip_policy.cuts.pool_capacity.get()).unwrap_or(4_096),
            &mut *pre_clk,
        );
        let sd = pre_clk.take_delta();
        if sd.sub_ticks() > 0 {
            global_metrics.record_phase(metrics::Phase::RestartLexHandoff, sd.sub_ticks());
            global_clock.merge_deltas([sd]);
        }
        if built_ctx.problems.postsolve.is_identity() {
            let _ = fixings_table.merge_fixings(&input.clone_state.carried_fixings);
        } else {
            if !records::is_column_identity(&built_ctx.problems.postsolve) {
                input.clone_state.carried_basis = None;
            }
            input.clone_state.carried_clauses =
                conflict::ConflictStore::from_policy(&mip_policy.kernel);
            input.clone_state.carried_pseudocosts = input
                .clone_state
                .carried_pseudocosts
                .take()
                .and_then(|pending| {
                    root_helpers::map_pseudocosts_to_reduced(pending, &built_ctx.problems.postsolve)
                });
            if let Some(fates) = built_ctx.problems.postsolve.column_fates() {
                let mapped: Vec<_> = input
                    .clone_state
                    .carried_fixings
                    .iter()
                    .filter_map(|fix| {
                        let &postsolve::Fate::Kept(red_col) = fates.get(fix.column.slot())? else {
                            return None;
                        };
                        (built_ctx
                            .problems
                            .postsolve
                            .unmerged_original_column(red_col)
                            == Some(fix.column))
                        .then(|| {
                            reduced_costs::GlobalFixing::new(
                                red_col,
                                fix.side,
                                fix.value,
                                fix.validity,
                            )
                        })
                    })
                    .collect();
                let _ = fixings_table.merge_fixings(&mapped);
            }
        }
        (built_ctx, None, Vec::new())
    };

    Ok(SetupOutcome::Ready(Box::new(PreparedContext {
        ctx_arc,
        carried_pseudocost_table,
        carried_orig_fixings,
        fixings_table,
        input,
        heur_delta,
    })))
}
