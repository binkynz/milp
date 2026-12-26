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
use crate::{self as search, commit, cut_carry, holds, pure_lp, restart, warm};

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
            telemetry: records::LevelTelemetry::without_closes(
                global_metrics.clone(),
                global_clock,
            ),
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
    mut env: LevelSetupEnv<'_>,
    mut acct: LevelSetupAccounting<'_>,
) -> Result<SetupOutcome, search::SearchError> {
    let mut fixings_table = reduced_costs::GlobalFixingTable::new();
    if let Some(cached) = env.cached_reduced.take() {
        let _ = fixings_table.merge_fixings(&input.clone_state.carried_fixings);
        return Ok(SetupOutcome::Ready(Box::new(PreparedContext {
            ctx_arc: cached.ctx,
            carried_pseudocost_table: cached.pseudocost_table,
            carried_orig_fixings: cached.orig_fixings,
            fixings_table,
            input,
            heur_delta: acct.heur_delta,
        })));
    }
    acct.observer.on_event(&search::SearchEvent::StageEntered {
        stage: search::DriverStage::Presolve,
        level: env.active_level,
    });
    let presolve_out = presolve_level(&env, &mut acct)?;
    let linear_presolve = state::LinearPresolve::of(&presolve_out);
    let Some(level_ctx) = level_ctx_of(presolve_out, env.prob, env.active_level.slot())? else {
        return Ok(SetupOutcome::Finished(Box::new(finish_infeasible(
            input, &env, acct,
        )?)));
    };
    let mut level_ctx = level_ctx.with_linear_presolve(linear_presolve);
    detect_root_symmetry(&mut level_ctx, &env, &mut acct)?;

    let ctx_arc = Arc::new(level_ctx);
    let postsolve = &ctx_arc.problems.postsolve;
    input.projected_basis = match input.projected_basis.take() {
        Some(carried) => Some(
            warm::crush(&carried, postsolve, acct.pre_clk)
                .map_err(|detail| search::SearchError::Invariant { detail })?,
        ),
        None => None,
    };
    cut_carry::lower_carried(
        &mut input.clone_state,
        postsolve,
        env.cert_pol,
        env.mip_policy.cuts.pool_capacity.as_usize(),
        acct.pre_clk,
    );
    let sd = acct.pre_clk.take_delta();
    if sd.sub_ticks() > 0 {
        acct.global_metrics
            .record_phase(metrics::Phase::RestartLexHandoff, sd.sub_ticks());
        acct.global_clock.merge_deltas([sd]);
    }
    carry_into_reduced_space(
        &mut input.clone_state,
        &mut fixings_table,
        postsolve,
        env.mip_policy,
    );

    Ok(SetupOutcome::Ready(Box::new(PreparedContext {
        ctx_arc,
        carried_pseudocost_table: None,
        carried_orig_fixings: Vec::new(),
        fixings_table,
        input,
        heur_delta: acct.heur_delta,
    })))
}

/// Presolves the level's problem within the remaining budget, unless a certificate must follow
/// the original rows.
fn presolve_level(
    env: &LevelSetupEnv<'_>,
    acct: &mut LevelSetupAccounting<'_>,
) -> Result<presolve_record::Outcome, search::SearchError> {
    let acceptance = if env.prob.families().is_empty() {
        space::Acceptance::Every
    } else {
        space::Acceptance::Refusing
    };
    let mut presolve_pol = env.mip_policy.presolve;
    if env.cert_pol.emit_vipr_certificate {
        presolve_pol.enabled = policy::Switch::Off;
    }
    let (presolve_out, pre_spent) = restart::execute::run_bounded_presolve(
        env.prob,
        presolve_pol,
        acceptance,
        env.mip_policy,
        acct.heur_scheduler.ablation_overrides(),
        (&mut *acct.global_clock, &mut *acct.pre_clk),
        env.cancel,
    )?;
    acct.global_metrics
        .record_phase(metrics::Phase::Presolve, pre_spent);

    Ok(presolve_out)
}

/// Builds the level context of a presolved problem, `None` when presolve proved it infeasible.
fn level_ctx_of(
    presolve_out: presolve_record::Outcome,
    prob: &Arc<problem::Problem>,
    active_slot: usize,
) -> Result<Option<state::LevelContext>, search::SearchError> {
    let (reduced, postsolve, structure) = match presolve_out {
        presolve_record::Outcome::Infeasible { .. } => return Ok(None),
        presolve_record::Outcome::Reduced(reduced) => (
            Arc::new(reduced.problem),
            reduced.postsolve,
            reduced.structure,
        ),
        presolve_record::Outcome::Stopped(stopped) => (
            Arc::new(stopped.partial.problem),
            stopped.partial.postsolve,
            stopped.partial.structure,
        ),
        presolve_record::Outcome::Unchanged {
            postsolve,
            structure,
            ..
        } => (Arc::clone(prob), *postsolve, *structure),
    };

    restart::root_restart::build_level_ctx(
        reduced,
        Arc::clone(prob),
        postsolve,
        structure,
        active_slot,
    )
    .map(Some)
}

/// Result of a level presolve proved infeasible.
fn finish_infeasible(
    input: super::SingleLevelInput,
    env: &LevelSetupEnv<'_>,
    acct: LevelSetupAccounting<'_>,
) -> Result<super::ControlledSliceResult, search::SearchError> {
    let cert = records::RootStopCert {
        cert_pol: env.cert_pol,
        #[cfg(feature = "vipr")]
        prob: env.prob,
        #[cfg(feature = "vipr")]
        mip_policy: env.mip_policy,
        #[cfg(feature = "vipr")]
        vipr_recorder: acct
            .vipr_recorder
            .as_mut()
            .and_then(vipr_bridge::TreeViprState::as_active_mut),
        #[cfg(not(feature = "vipr"))]
        _marker: std::marker::PhantomData,
    }
    .emit(env.active_level, None, acct.global_clock)?;
    let clone_state = input.clone_state;

    Ok(super::ControlledSliceResult {
        result: super::SingleLevelResult {
            outcome: records::unheld_outcome(
                env.active_level,
                search::SolveStatus::Infeasible,
                None,
                None,
                0,
                acct.global_clock,
            ),
            incumbent: None,
            ray: None,
            optimality: None,
            carryover: records::LevelCarryover {
                final_basis: clone_state.carried_basis,
                surviving_cuts: clone_state.carried_cuts,
                carried_below: clone_state.carried_below,
                surviving_clauses: clone_state.carried_clauses,
                surviving_fixings: clone_state.carried_fixings,
                surviving_pseudocosts: clone_state.carried_pseudocosts,
                root_postsolve: None,
                root_reduced_costs: None,
                cached_reduced: None,
            },
            heur_delta: acct.heur_delta,
            telemetry: records::LevelTelemetry::without_closes(
                acct.global_metrics.clone(),
                acct.global_clock,
            ),
            cert,
        },
        resumable: None,
    })
}

/// Detects the symmetries of the reduced problem before its root when the policy asks for it.
fn detect_root_symmetry(
    level_ctx: &mut state::LevelContext,
    env: &LevelSetupEnv<'_>,
    acct: &mut LevelSetupAccounting<'_>,
) -> Result<(), search::SearchError> {
    let mip_policy = env.mip_policy;
    if !env.cert_pol.permits_symmetry(mip_policy.symmetry.enabled)
        || mip_policy.symmetry.trigger != policy::SymmetryTrigger::Root
        || !matches!(
            search::check_budget(mip_policy, acct.global_clock, env.cancel),
            clock::CheckOutcome::Continue
        )
    {
        return Ok(());
    }
    let rem_sym = search::remaining_work_sub_ticks(mip_policy, acct.global_clock);
    let sym_det = records::run_bounded_symmetry(
        &level_ctx.problems.problem,
        mip_policy,
        rem_sym,
        env.cancel,
        acct.pre_clk,
    )?;
    let sd = acct.pre_clk.take_delta();
    acct.global_metrics
        .record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
    acct.global_clock.merge_deltas([sd]);
    if !sym_det.propagator.is_empty() {
        level_ctx.symmetry = Some(Arc::new(sym_det.propagator));
    }

    Ok(())
}

/// Restates the carried fixings and pseudocosts in the reduced columns, dropping the basis and
/// clauses that do not translate.
fn carry_into_reduced_space(
    clone_state: &mut holds::LexWorkingClone,
    fixings_table: &mut reduced_costs::GlobalFixingTable,
    postsolve: &postsolve::Postsolve,
    mip_policy: &policy::MipPolicy,
) {
    if postsolve.is_identity() {
        let _ = fixings_table.merge_fixings(&clone_state.carried_fixings);
        return;
    }
    if !records::is_column_identity(postsolve) {
        clone_state.carried_basis = None;
    }
    clone_state.carried_clauses = conflict::ConflictStore::from_policy(&mip_policy.kernel);
    clone_state.carried_pseudocosts = clone_state
        .carried_pseudocosts
        .take()
        .and_then(|pending| root_helpers::map_pseudocosts_to_reduced(pending, postsolve));
    let mapped: Vec<_> = clone_state
        .carried_fixings
        .iter()
        .filter_map(|fix| {
            let red_col = postsolve.unmerged_reduced_column(fix.column.into())?;
            Some(reduced_costs::GlobalFixing::new(
                red_col.id(),
                fix.side,
                fix.value,
                fix.validity,
            ))
        })
        .collect();
    let _ = fixings_table.merge_fixings(&mapped);
}
