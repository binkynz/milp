//! Pre-LP primal point discovery and post-LP root heuristic portfolio dispatch.

use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, problem};
use milp_core::{clock, invariant};
use milp_lp::solver as lp_solver;

use crate::metrics;
use crate::node::{candidate, eval, state};
use crate::primal::{self, jump, lock_fixing, neighborhood, submip};
use crate::schedule;
use crate::solve::{self, barrier, commit, coordinator, level_state};

pub(crate) fn run_pre_lp_first_point(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    cancel_atomic: Option<&AtomicBool>,
) -> Result<Option<state::IncumbentState>, solve::SolveError> {
    let cfg = &spec.execution.cfg;
    let slot_arc = runner.slots.first().ok_or_else(|| {
        solve::SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::pre_lp::slot"))
    })?;
    let mut slot = slot_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let bounds = primal::active_bounds_vec(&st.shared.ctx.problems.problem, &[]);
    let nnz: u64 = st
        .shared
        .ctx
        .problems
        .problem
        .rows()
        .iter()
        .map(|(_, row)| u64::try_from(row.terms().len()).unwrap_or(0))
        .sum::<u64>()
        .max(1);
    let rem_budget =
        level_state::remaining_single_work(spec, st, slot.state.runtime.clock.unflushed_raw());
    if rem_budget == Some(0) {
        drop(slot);
        let pre_out = runner.flush_main_slot();
        st.shared
            .state
            .commit_epoch_barrier(vec![pre_out], &st.shared.ctx, cfg);
        return Ok(None);
    }

    let rt = &mut slot.state.runtime;
    let mut limit_frame = rt.clock.push_frame(rem_budget.unwrap_or(u64::MAX / 2));

    let lock_budget = nnz.saturating_mul(6).clamp(
        schedule::PRE_LP_LOCK_FIXING_FLOOR,
        schedule::PRE_LP_LOCK_FIXING_CAP,
    );
    let (lock_res, lock_spent) = {
        let mut frame = limit_frame.push_frame(lock_budget);
        let res = lock_fixing::lock_fixing_detailed(
            &st.shared.ctx.problems.problem,
            &st.shared.ctx.problems.structure,
            st.shared.ctx.objective.active_level,
            &bounds,
            &mut frame,
            cancel_atomic,
        );
        let sp = frame.finish();
        (res, sp)
    };
    let (jump_out, spent, sub_inc_opt, sub_spent) = if limit_frame.is_expired() {
        (primal::LpFreeOutcome::NoPoint, 0_u64, None, 0_u64)
    } else {
        match lock_res {
            lock_fixing::LockFixingOutcome::Candidate(cand) => {
                (primal::LpFreeOutcome::Candidate(cand), 0_u64, None, 0_u64)
            }
            lock_fixing::LockFixingOutcome::Partial {
                seed: seed_vals,
                fixed,
                free_integers,
            } => {
                let mut sub_found = None;
                let mut sub_used = 0_u64;
                if free_integers > 0
                    && fixed.len().saturating_mul(2) >= free_integers
                    && !fixed.is_empty()
                {
                    let keep = fixed.len().min(free_integers.div_ceil(2));
                    if let Some(prefix) = fixed.get(..keep) {
                        let fspec = neighborhood::NeighborhoodSpec::new(
                            &st.shared.ctx.problems.problem,
                            st.shared.ctx.objective.active_level,
                            &bounds,
                            submip::SubMipKind::Fixing,
                        )
                        .with_fixed_assignments(Some(prefix));
                        let child_budget = nnz
                            .saturating_mul(8)
                            .clamp(schedule::PRE_LP_SUBMIP_FLOOR, schedule::PRE_LP_SUBMIP_CAP);
                        let sub_out = submip::SubMipRunner::new().run_inline(
                            &fspec,
                            cfg,
                            child_budget,
                            limit_frame.clock_mut(),
                            cancel_atomic,
                        );
                        sub_used = match sub_out {
                            submip::SubMipStepOutcome::Found {
                                point: pt,
                                spent_raw,
                            } => {
                                sub_found = Some(candidate::CandidatePoint::ReducedIntegral(pt));
                                spent_raw
                            }
                            submip::SubMipStepOutcome::Yielded { spent_raw }
                            | submip::SubMipStepOutcome::Infeasible { spent_raw }
                            | submip::SubMipStepOutcome::Exhausted { spent_raw }
                            | submip::SubMipStepOutcome::Cancelled { spent_raw } => spent_raw,
                        };
                    }
                }
                if let Some(cand) = sub_found {
                    (
                        primal::LpFreeOutcome::Candidate(cand),
                        0_u64,
                        None,
                        sub_used,
                    )
                } else if limit_frame.is_expired() {
                    (primal::LpFreeOutcome::NoPoint, 0_u64, None, sub_used)
                } else {
                    let jump_cfg = jump::JumpConfig {
                        idle_limit: nnz.saturating_mul(64).clamp(
                            schedule::PRE_LP_JUMP_IDLE_MIN,
                            schedule::PRE_LP_JUMP_IDLE_MAX,
                        ),
                        sample: 25,
                        ..jump::JumpConfig::default()
                    };
                    let freq = jump::JumpRequest::new(
                        &st.shared.ctx.problems.problem,
                        st.shared.ctx.objective.active_level,
                        &bounds,
                        &seed_vals,
                        jump_cfg,
                    )
                    .with_cancel(cancel_atomic);
                    let budget = cfg
                        .control
                        .work
                        .slice
                        .grain
                        .get()
                        .saturating_mul(64)
                        .max(nnz.saturating_mul(16))
                        .min(schedule::PRE_LP_WALK_WORK_CAP);
                    let mut frame = limit_frame.push_frame(budget);
                    let out = jump::FeasibilityJump::new().run(&freq, &mut rt.rng, &mut frame);
                    let sp = frame.finish();
                    (out, sp, None, sub_used)
                }
            }
        }
    };
    let mut found = sub_inc_opt;
    let mut eval_spent = 0_u64;
    if let primal::LpFreeOutcome::Candidate(cand) = jump_out
        && !limit_frame.is_expired()
    {
        let mut frame = limit_frame.push_frame(schedule::PRE_LP_EVAL_CAP);
        let piv_lim = lp_solver::PivotLimit::new(schedule::PRE_LP_EVAL_PIVOTS);
        let eval_res = eval::evaluate_candidate_with_limit(
            &st.shared.ctx,
            st.shared.state.incumbent_objective(),
            cand,
            Some(piv_lim),
            frame.clock_mut(),
            cancel_atomic,
        );
        eval_spent = frame.finish();
        found = eval_res.incumbent;
    }
    let _ = limit_frame.finish();

    slot.state
        .pending
        .metrics
        .record_phase(metrics::Phase::RootHeuristics, lock_spent);
    if sub_spent > 0 {
        slot.state
            .pending
            .metrics
            .record_heur_lp(metrics::Phase::SubMip, sub_spent);
    }
    if spent > 0 {
        slot.state
            .pending
            .metrics
            .record_phase(metrics::Phase::RootHeuristics, spent);
    }
    if eval_spent > 0 {
        slot.state
            .pending
            .metrics
            .record_heur_lp(metrics::Phase::RootHeuristics, eval_spent);
    }
    drop(slot);
    let pre_out = runner.flush_main_slot();
    st.shared
        .state
        .commit_epoch_barrier(vec![pre_out], &st.shared.ctx, cfg);

    Ok(found)
}

/// Runs post-LP root heuristics planned deterministically by [`schedule::plan_root_heuristics`].
pub(crate) fn run_root_heuristics(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    runtime: &mut solve::LevelRuntime<'_, '_, '_>,
) -> Result<(), solve::SolveError> {
    if st.root.primals.is_none() || st.root.warm.basis.is_none() {
        return Ok(());
    }
    let pre_lp_inc = if st.shared.state.incumbent.is_some() {
        schedule::PreLpIncumbentStatus::Present
    } else {
        schedule::PreLpIncumbentStatus::None
    };
    let Some(plan) = schedule::plan_root_heuristics(
        &spec.execution.cfg,
        &st.shared.state.metrics,
        runner.num_workers(),
        pre_lp_inc,
    ) else {
        return Ok(());
    };
    if plan.deferred_stage == schedule::DeferredRootTransition::MarkDone {
        st.scheduler.policy.heuristics.deferred_root = schedule::DeferredRootStage::Done;
    }

    dispatch_root_plan(spec, st, runner, &plan, runtime.cancel)
}

/// Executes a [`schedule::RootHeurPlan`] sequentially (single worker) or across all workers.
pub(crate) fn dispatch_root_plan(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    plan: &schedule::RootHeurPlan,
    cancel: Option<&clock::CancelToken>,
) -> Result<(), solve::SolveError> {
    let Some(relaxed) = st.root.primals.clone() else {
        return Ok(());
    };
    let Some(parent_basis) = st.root.warm.basis.clone() else {
        return Ok(());
    };
    if plan.roles.is_empty() {
        return Ok(());
    }

    let num_workers = runner.num_workers();
    let lock_scan = schedule::LockScanPolicy::ScanStatic;
    if num_workers == 1 {
        let mut post_lp_improved = false;
        let root_heur_start = st
            .shared
            .state
            .metrics
            .phase_raw(metrics::Phase::RootHeuristics);
        for &role in &plan.roles {
            if level_state::is_gap_closed(st)
                || post_lp_improved
                || level_state::work_limit_reached(spec, st)
                || clock::CancelToken::any_cancelled(cancel)
            {
                break;
            }
            let spent_root_heur = st
                .shared
                .state
                .metrics
                .phase_raw(metrics::Phase::RootHeuristics)
                .saturating_sub(root_heur_start);
            if spent_root_heur >= plan.phase_cap {
                break;
            }
            let rem_phase = plan.phase_cap.saturating_sub(spent_root_heur);
            let before_obj = st.shared.state.incumbent_objective().cloned();
            let step_cutoff = st
                .shared
                .state
                .incumbent_objective()
                .and_then(|inc| st.shared.ctx.objective.cutoff_config.safe_lp_cutoff(inc));
            let task = schedule::EpochTask::RootHeuristic {
                role,
                context: schedule::RootHeurContext {
                    parent_basis: parent_basis.clone(),
                    relaxed: relaxed.clone(),
                    cutoff: step_cutoff,
                    phase_budget: Some(rem_phase),
                    lock_scan,
                },
            };
            let results = coordinator::run_epoch_dispatch(
                spec,
                st,
                runner,
                barrier::EpochDispatchPlan {
                    tasks: vec![task],
                    allow_shallow_sb: schedule::ShallowSbDirective::Disabled,
                    effective_node_cuts: 0,
                },
                cancel,
            )?;
            let _ = commit::commit_worker_results(spec, st, results)?;
            if plan.stop_policy == schedule::RootHeurStopPolicy::StopOnImprovement
                && st.shared.state.incumbent_objective() != before_obj.as_ref()
            {
                post_lp_improved = true;
            }
        }
        return Ok(());
    }

    let cutoff = st
        .shared
        .state
        .incumbent_objective()
        .and_then(|inc| st.shared.ctx.objective.cutoff_config.safe_lp_cutoff(inc));
    let tasks: Vec<schedule::EpochTask> = (0..num_workers)
        .map(|w| match plan.roles.get(w).copied() {
            Some(role) => schedule::EpochTask::RootHeuristic {
                role,
                context: schedule::RootHeurContext {
                    parent_basis: parent_basis.clone(),
                    relaxed: relaxed.clone(),
                    cutoff,
                    phase_budget: Some(plan.phase_cap),
                    lock_scan,
                },
            },
            None => schedule::EpochTask::Idle,
        })
        .collect();
    let results = coordinator::run_epoch_dispatch(
        spec,
        st,
        runner,
        barrier::EpochDispatchPlan {
            tasks,
            allow_shallow_sb: schedule::ShallowSbDirective::Disabled,
            effective_node_cuts: 0,
        },
        cancel,
    )?;
    let _ = commit::commit_worker_results(spec, st, results)?;

    Ok(())
}

pub(crate) fn extract_rounded_integers(problem: &problem::MipProblem, primals: &[f64]) -> Vec<i64> {
    problem
        .columns()
        .iter()
        .map(|(col_id, col_def)| {
            if col_def.integrality() == column::Integrality::Integer {
                let raw_val = primals.get(col_id.slot()).copied().unwrap_or(0.0);
                if !raw_val.is_finite() {
                    0
                } else {
                    raw_val.round().to_i64().unwrap_or_else(|| {
                        if raw_val.is_sign_negative() {
                            i64::MIN
                        } else {
                            i64::MAX
                        }
                    })
                }
            } else {
                0
            }
        })
        .collect()
}
