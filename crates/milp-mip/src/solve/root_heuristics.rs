//! Pre-LP primal point discovery and post-LP root heuristic portfolio dispatch.
//!
//! # References
//!
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.
//! - Matteo Fischetti, Fred Glover, Andrea Lodi (2005). The feasibility pump. Mathematical
//!   Programming 104(1):91-104.

use std::collections::BTreeSet;
use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, problem};
use milp_core::{clock, domain, invariant};
use milp_lp::solver as lp_solver;

use crate::metrics;
use crate::node::{candidate, eval, state};
use crate::primal::{self, jump, lock_fixing, neighborhood, submip};
use crate::schedule::{self, heuristics};
use crate::solve::{self, barrier, commit, epoch_exec, level_state, root_tasks};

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
        st.shared.state.metrics.merge_delta(pre_out.metrics);
        return Ok(None);
    }

    let rt = &mut slot.state.runtime;
    let mut limit_frame = rt.clock.push_frame(rem_budget.unwrap_or(u64::MAX / 2));

    let problem = &st.shared.ctx.problems.problem;
    let structure_store = &st.shared.ctx.problems.structure;
    let active_level = st.shared.ctx.objective.active_level;
    let grain = cfg.control.work.slice.grain.get();
    let sparse_wide = is_sparse_wide_mip(problem, nnz);
    let fast_cap = schedule::fast_pre_lp_cap(nnz);
    let pre_lp_cap = if sparse_wide { fast_cap } else { u64::MAX / 2 };
    let mut pre_lp_frame = limit_frame.push_frame(pre_lp_cap);
    let lock_budget = {
        let base = nnz
            .saturating_mul(6)
            .clamp(grain.saturating_mul(2), schedule::PRE_LP_LOCK_FIXING_CAP);
        if sparse_wide {
            base.min(fast_cap / 2)
        } else {
            base
        }
    };
    let (lock_res, lock_spent) = {
        let mut frame = pre_lp_frame.push_frame(lock_budget);
        let res = lock_fixing::lock_fixing_detailed(
            problem,
            structure_store,
            active_level,
            &bounds,
            &mut frame,
            cancel_atomic,
        );
        let sp = frame.finish();
        (res, sp)
    };
    let (jump_out, spent, sub_inc_opt, sub_spent, sub_lp_spent) = if pre_lp_frame.is_expired() {
        (primal::LpFreeOutcome::NoPoint, 0_u64, None, 0_u64, 0_u64)
    } else {
        match lock_res {
            lock_fixing::LockFixingOutcome::Candidate(cand) => (
                primal::LpFreeOutcome::Candidate(cand),
                0_u64,
                None,
                0_u64,
                0_u64,
            ),
            lock_fixing::LockFixingOutcome::Partial {
                seed: seed_vals,
                fixed,
                free_integers,
            } => {
                let mut sub_found = None;
                let mut sub_used = 0_u64;
                let mut sub_lp_used = 0_u64;
                if free_integers > 0
                    && fixed.len().saturating_mul(2) >= free_integers
                    && !fixed.is_empty()
                {
                    let keep = fixed.len().min(free_integers.div_ceil(2));
                    if let Some(prefix) = fixed.get(..keep) {
                        let fspec = neighborhood::NeighborhoodSpec::new(
                            problem,
                            active_level,
                            &bounds,
                            submip::SubMipKind::Fixing,
                        )
                        .with_fixed_assignments(Some(prefix));
                        let child_budget = {
                            let base = nnz
                                .saturating_mul(8)
                                .clamp(schedule::PRE_LP_SUBMIP_FLOOR, schedule::PRE_LP_SUBMIP_CAP);
                            if sparse_wide {
                                base.min(fast_cap / 2).max(grain.saturating_mul(2))
                            } else {
                                base
                            }
                        };
                        let sub_mark = metrics::HeurClockMark::start(pre_lp_frame.clock_mut());
                        let sub_out = submip::SubMipRunner::new().run_inline(
                            &fspec,
                            cfg,
                            child_budget,
                            pre_lp_frame.clock_mut(),
                            cancel_atomic,
                        );
                        let (_, sub_lp) = sub_mark.finish(pre_lp_frame.clock_mut());
                        sub_lp_used = sub_lp;
                        sub_used = match sub_out {
                            submip::SubMipStepOutcome::Found { values, spent_raw } => {
                                sub_found =
                                    Some(candidate::CandidatePoint::ReducedRational(values));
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
                        sub_lp_used,
                    )
                } else if pre_lp_frame.is_expired() {
                    (
                        primal::LpFreeOutcome::NoPoint,
                        0_u64,
                        None,
                        sub_used,
                        sub_lp_used,
                    )
                } else {
                    let jump_cfg = jump::JumpConfig {
                        idle_limit: {
                            let base = nnz.saturating_mul(64).clamp(
                                schedule::PRE_LP_JUMP_IDLE_MIN,
                                schedule::PRE_LP_JUMP_IDLE_MAX,
                            );
                            if sparse_wide {
                                base.min(fast_cap)
                            } else {
                                base
                            }
                        },
                        sample: 25,
                        ..jump::JumpConfig::default()
                    };
                    let freq = jump::JumpRequest::new(
                        problem,
                        active_level,
                        &bounds,
                        &seed_vals,
                        jump_cfg,
                    )
                    .with_cancel(cancel_atomic);
                    let budget = {
                        let base = nnz
                            .saturating_mul(16)
                            .clamp(grain.saturating_mul(2), schedule::PRE_LP_WALK_WORK_CAP);
                        if sparse_wide {
                            base.min(fast_cap)
                        } else {
                            base
                        }
                    };
                    let mut frame = pre_lp_frame.push_frame(budget);
                    let out = jump::FeasibilityJump::new().run(&freq, &mut rt.rng, &mut frame);
                    let sp = frame.finish();
                    (out, sp, None, sub_used, sub_lp_used)
                }
            }
        }
    };
    let _ = pre_lp_frame.finish();
    let mut found = sub_inc_opt;
    let mut eval_spent = 0_u64;
    let mut eval_lp = 0_u64;
    if let primal::LpFreeOutcome::Candidate(cand) = jump_out
        && !limit_frame.is_expired()
    {
        let eval_mark = metrics::HeurClockMark::start(limit_frame.clock_mut());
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
        let _ = frame.finish();
        let (ev_tot, ev_lp) = eval_mark.finish(limit_frame.clock_mut());
        eval_spent = ev_tot;
        eval_lp = ev_lp;
        found = eval_res.incumbent;
    }
    let _ = limit_frame.finish();

    slot.state
        .pending
        .metrics
        .record_phase(metrics::Phase::RootHeuristics, lock_spent);
    if sub_spent > 0 {
        slot.state.pending.metrics.record_heur_split(
            metrics::Phase::SubMip,
            sub_spent,
            sub_lp_spent,
        );
    }
    if spent > 0 {
        slot.state
            .pending
            .metrics
            .record_phase(metrics::Phase::RootHeuristics, spent);
    }
    if eval_spent > 0 {
        slot.state.pending.metrics.record_heur_split(
            metrics::Phase::RootHeuristics,
            eval_spent,
            eval_lp,
        );
    }
    drop(slot);
    let pre_out = runner.flush_main_slot();
    st.shared.state.metrics.merge_delta(pre_out.metrics);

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
    let inline_rounding_spent = if runner.num_workers() > 1 && st.shared.state.incumbent.is_none() {
        run_inline_root_rounding(spec, st, runner, runtime.cancel)?
    } else {
        0
    };
    level_state::emit_progress(spec, st, runtime);
    if level_state::is_gap_closed(st)
        || level_state::work_limit_reached(spec, st)
        || clock::CancelToken::any_cancelled(runtime.cancel)
    {
        return Ok(());
    }
    // Do not let a very loose pre-LP incumbent (> 20% LP gap or unbounded/unknown dual bound)
    // halve root heuristic budget or skip LP-guided root repair.
    let pre_lp_inc = classify_pre_lp_incumbent(
        st.shared.state.incumbent.is_some(),
        st.shared.state.metrics.optimality_gap_ppm(),
    );
    let nnz = schedule::problem_nnz(&st.shared.ctx.problems.problem);
    let Some(plan) = schedule::plan_root_heuristics(
        &spec.execution.cfg,
        &st.shared.state.metrics,
        nnz,
        runner.num_workers(),
        pre_lp_inc,
    ) else {
        return Ok(());
    };
    if plan.deferred_stage == schedule::DeferredRootTransition::MarkDone {
        st.scheduler.policy.heuristics.deferred_root = schedule::DeferredRootStage::Done;
    }
    if plan.roles.is_empty() || clock::CancelToken::any_cancelled(runtime.cancel) {
        return Ok(());
    }

    dispatch_root_plan_with_spent(
        spec,
        st,
        runner,
        &plan,
        inline_rounding_spent,
        runtime.cancel,
    )
}

fn run_inline_root_rounding(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    cancel: Option<&clock::CancelToken>,
) -> Result<u64, solve::SolveError> {
    let Some(relaxed) = st.root.primals.as_deref() else {
        return Ok(0);
    };
    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let bounds = primal::active_bounds_vec(&st.shared.ctx.problems.problem, &[]);
    let eval_view = barrier::EvalHeuristicView {
        ctx: &st.shared.ctx,
        cfg: &spec.execution.cfg,
        incumbent_bound: st.shared.state.incumbent_objective(),
        node_lp_raw: st.shared.state.metrics.node_lp_raw(),
        single_rem: None,
    };
    let res = {
        let slot_arc = runner.slots.first().ok_or_else(|| {
            solve::SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::root_heur::slot"))
        })?;
        let mut slot = slot_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slot.heur_delta = heuristics::HeuristicDelta::new(slot.state.runtime.worker_id);
        let found = root_tasks::run_root_rounding_with_eval(
            &mut slot,
            &eval_view,
            &st.scheduler.policy.heur_mgr,
            &st.shared.state.metrics,
            &bounds,
            relaxed,
            cancel_atomic,
        );
        let mut out = slot.state.flush_epoch_output();
        out.incumbent = found;
        barrier::WorkerEpochResult::empty(out, slot.heur_delta)
    };
    let spent = res
        .output
        .metrics
        .work
        .phase_raw
        .get(metrics::Phase::RootHeuristics.index())
        .copied()
        .unwrap_or(0);
    let _ = commit::commit_worker_results(spec, st, vec![res])?;

    Ok(spent)
}

/// Executes a [`schedule::RootHeurPlan`] sequentially (single worker) or across all workers.
pub(crate) fn dispatch_root_plan(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    plan: &schedule::RootHeurPlan,
    cancel: Option<&clock::CancelToken>,
) -> Result<(), solve::SolveError> {
    dispatch_root_plan_with_spent(spec, st, runner, plan, 0, cancel)
}

fn dispatch_root_plan_with_spent(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    plan: &schedule::RootHeurPlan,
    prior_root_heur_spent: u64,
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
        let had_inc_at_start = st.shared.state.incumbent.is_some();
        let lp_raw = st
            .shared
            .state
            .metrics
            .node_lp_raw()
            .max(st.shared.state.metrics.phase_raw(metrics::Phase::RootLp));
        let mut effective_phase_cap = plan.phase_cap;
        let nnz_post = schedule::problem_nnz(&st.shared.ctx.problems.problem);
        if !had_inc_at_start
            && lp_raw > 0
            && is_sparse_wide_mip(&st.shared.ctx.problems.problem, nnz_post)
        {
            effective_phase_cap = effective_phase_cap
                .min(lp_raw.saturating_mul(2).max(schedule::PRE_LP_FAST_WORK_CAP));
        }
        let mut post_lp_improved = false;
        let root_heur_baseline = if had_inc_at_start {
            st.shared
                .state
                .metrics
                .phase_raw(metrics::Phase::RootHeuristics)
        } else {
            0
        };
        let submip_start = st.shared.state.metrics.phase_raw(metrics::Phase::SubMip);
        for &role in &plan.roles {
            if level_state::is_gap_closed(st)
                || post_lp_improved
                || level_state::work_limit_reached(spec, st)
                || clock::CancelToken::any_cancelled(cancel)
            {
                break;
            }
            let spent_heur = st
                .shared
                .state
                .metrics
                .phase_raw(metrics::Phase::RootHeuristics)
                .saturating_sub(root_heur_baseline);
            let spent_sub = st
                .shared
                .state
                .metrics
                .phase_raw(metrics::Phase::SubMip)
                .saturating_sub(submip_start);
            let spent_root_heur = spent_heur.saturating_add(spent_sub);
            if spent_root_heur >= effective_phase_cap {
                break;
            }
            let rem_phase = effective_phase_cap.saturating_sub(spent_root_heur);
            let before_obj = st.shared.state.incumbent_objective().cloned();
            // Skip redundant LP-free constructive walk once any incumbent is already available.
            if before_obj.is_some() && role == schedule::RootHeurRole::LpFreeWalk {
                continue;
            }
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
            let results = epoch_exec::run_epoch_dispatch(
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

    let pace = &spec.execution.cfg.search.heur.pace;
    let total_budget = if st.shared.state.incumbent.is_none() {
        plan.phase_cap.saturating_sub(prior_root_heur_spent)
    } else {
        plan.phase_cap.min(pace.root_parallel_inc_max.get())
    };
    if total_budget == 0 {
        return Ok(());
    }
    let total_roles = u64::try_from(plan.roles.len()).unwrap_or(1).max(1);
    let share = (total_budget / total_roles).max(1);
    let worker_floor = pace
        .root_parallel_worker_floor
        .get()
        .min(total_budget / total_roles);
    let per_worker_cap = share.max(worker_floor).max(1);

    let mut improved = false;
    for chunk in plan.roles.chunks(num_workers) {
        if level_state::is_gap_closed(st)
            || improved
            || level_state::work_limit_reached(spec, st)
            || clock::CancelToken::any_cancelled(cancel)
        {
            break;
        }
        let before_obj = st.shared.state.incumbent_objective().cloned();
        let cutoff = st
            .shared
            .state
            .incumbent_objective()
            .and_then(|inc| st.shared.ctx.objective.cutoff_config.safe_lp_cutoff(inc));
        let tasks: Vec<schedule::EpochTask> = (0..num_workers)
            .map(|w| match chunk.get(w).copied() {
                Some(role) => schedule::EpochTask::RootHeuristic {
                    role,
                    context: schedule::RootHeurContext {
                        parent_basis: parent_basis.clone(),
                        relaxed: relaxed.clone(),
                        cutoff,
                        phase_budget: Some(per_worker_cap),
                        lock_scan,
                    },
                },
                None => schedule::EpochTask::Idle,
            })
            .collect();
        let results = epoch_exec::run_epoch_dispatch(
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
        if plan.stop_policy == schedule::RootHeurStopPolicy::StopOnImprovement
            && st.shared.state.incumbent_objective() != before_obj.as_ref()
        {
            improved = true;
        }
    }

    Ok(())
}

fn is_sparse_wide_mip(problem: &problem::MipProblem, nnz: u64) -> bool {
    let nrows = u64::try_from(problem.rows().len()).unwrap_or(0);
    let ncols = u64::try_from(problem.columns().len()).unwrap_or(0);
    if ncols == 0 || nrows == 0 {
        return false;
    }

    ncols < 20_000 && ncols >= nrows.saturating_mul(4) && nnz <= ncols.saturating_mul(4)
}

pub(crate) fn classify_pre_lp_incumbent(
    has_incumbent: bool,
    gap_ppm: Option<u64>,
) -> schedule::PreLpIncumbentStatus {
    let tight = has_incumbent && gap_ppm.is_some_and(|gap| gap <= schedule::PRE_LP_WIDE_GAP_PPM);
    if tight {
        schedule::PreLpIncumbentStatus::Present
    } else {
        schedule::PreLpIncumbentStatus::None
    }
}

/// Collects active root variable bounds from `slot`'s constraint-propagation trail, falling back to
/// problem column bounds.
pub(crate) fn collect_slot_bounds(
    slot: &barrier::WorkerSlot,
    problem: &problem::MipProblem,
) -> Vec<domain::Bounds> {
    problem
        .columns()
        .iter()
        .map(|(col_id, col_def)| {
            slot.state
                .relaxation
                .trail
                .bounds(col_id)
                .unwrap_or_else(|| col_def.bounds())
        })
        .collect()
}

/// Commits root worker epoch outputs prior to pushing the initial `root_node` into
/// [`crate::node::store::NodeStore`], preserving canonical `WorkerId` ordering without prematurely
/// sealing an empty frontier tree's global lower bound equal to the incumbent.
pub(crate) fn commit_pre_frontier_outputs(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    mut outputs: Vec<state::WorkerEpochOutput>,
) {
    if outputs.is_empty() {
        return;
    }
    outputs.sort_by_key(state::WorkerEpochOutput::worker);
    let prev_inc = st.shared.state.incumbent_objective().cloned();
    let active_level = st.shared.ctx.objective.active_level;
    let empty_live = BTreeSet::new();
    let mut metric_deltas = Vec::with_capacity(outputs.len());

    for mut out in outputs {
        if let Some(inc) = out.incumbent.take()
            && st.shared.state.offer_incumbent_for_level(active_level, inc)
        {
            out.metrics.tree.events.incumbents_found =
                out.metrics.tree.events.incumbents_found.saturating_add(1);
        }
        st.shared
            .state
            .tree
            .global_fixings
            .extend(out.learning.global_fixings);
        for rec in out.learning.cuts.learned_clauses {
            st.shared.state.cuts.conflict_clauses.insert_with_lbd(
                rec.lits,
                rec.lbd,
                rec.validity,
                &empty_live,
            );
        }
        metric_deltas.push(out.metrics);
    }

    st.shared.state.metrics.merge_deltas(metric_deltas);
    let inc_ub = st.shared.state.incumbent_objective().cloned();
    let _ = st.shared.state.metrics.update_bounds(None, inc_ub);
    if st.shared.state.incumbent_objective() != prev_inc.as_ref() {
        level_state::refresh_after_incumbent(spec, st);
    }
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

#[cfg(test)]
mod tests {
    use milp_core::{domain, model};

    use crate::schedule;

    #[test]
    fn classify_pre_lp_incumbent_treats_wide_or_unbounded_gap_as_none() {
        assert_eq!(
            super::classify_pre_lp_incumbent(false, Some(0)),
            schedule::PreLpIncumbentStatus::None
        );
        assert_eq!(
            super::classify_pre_lp_incumbent(true, None),
            schedule::PreLpIncumbentStatus::None
        );
        assert_eq!(
            super::classify_pre_lp_incumbent(true, Some(schedule::PRE_LP_WIDE_GAP_PPM + 1)),
            schedule::PreLpIncumbentStatus::None
        );
        assert_eq!(
            super::classify_pre_lp_incumbent(true, Some(schedule::PRE_LP_WIDE_GAP_PPM)),
            schedule::PreLpIncumbentStatus::Present
        );
    }

    #[test]
    fn extract_rounded_integers_rounds_integers_and_zeroes_continuous_and_non_finite() {
        let mut pb = model::builder::Builder::new();
        let x0 = pb
            .column_domain(
                domain::Bounds::new(0, 10).unwrap(),
                model::column::Integrality::Integer,
            )
            .unwrap();
        let x1 = pb
            .column_domain(
                domain::Bounds::new(0, 10).unwrap(),
                model::column::Integrality::Continuous,
            )
            .unwrap();
        let x2 = pb
            .column_domain(
                domain::Bounds::new(0, 10).unwrap(),
                model::column::Integrality::Integer,
            )
            .unwrap();
        let _ = (x0, x1, x2);
        let prob = pb.build();
        let rounded = super::extract_rounded_integers(&prob, &[2.6, 4.9, f64::NAN]);
        assert_eq!(rounded, vec![3, 0, 0]);
    }
}
