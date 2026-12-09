//! Main single-level epoch coordination loop, barrier dispatch, and restart orchestration.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::clock;
use milp_core::model::level;

use crate::config::types;
use crate::metrics;
use crate::node::state;
use crate::schedule::{self, epoch, heuristics};
use crate::solve::{
    self, barrier, commit, epoch_exec, holds, level_state, pure_lp, root, root_heuristics,
};
#[cfg(feature = "vipr")]
use crate::vipr::{self, stitch};

pub(crate) fn run_epoch_coordinator(
    spec: solve::LevelSpec,
    mut runtime: solve::LevelRuntime<'_, '_, '_>,
) -> Result<solve::LevelResult, solve::SolveError> {
    let problem = &spec.input.problem;
    let active_level = spec.input.active_level;
    let cfg = &spec.execution.cfg;
    if problem.objectives().level(active_level).is_none() {
        return Err(solve::SolveError::InvalidLevel(active_level));
    }

    #[cfg(feature = "vipr")]
    let mut vipr_recorder = if cfg.runtime.certified.is_on() {
        Some(vipr::ViprRecorder::new(
            problem,
            active_level,
            cfg,
            &spec.execution.execution,
            spec.raw.rescale.as_deref(),
        )?)
    } else {
        None
    };

    if let Some(cancel_tok) = runtime.cancel
        && cancel_tok.is_cancelled()
    {
        let m = metrics::SearchMetrics::new(
            cfg.control.work.family_weights(),
            cfg.search.heur.pace.lp_floor.get(),
        );
        let res = solve::LevelResult::new(
            solve::LevelVerdict::Unknown,
            solve::StopReason::Cancelled,
            m,
        );
        #[cfg(feature = "vipr")]
        if let Some(ref mut rec) = vipr_recorder {
            let mut res = res;
            level_state::emit_vipr_into_result(rec, None, None, None, &mut res)?;
            return Ok(res);
        }
        return Ok(res);
    }

    if pure_lp::can_dispatch(&spec) {
        let mut req = solve::SolveRequest::new(Arc::clone(problem), active_level)
            .with_held(spec.input.held_limits.clone())
            .with_exact_held(spec.input.exact_held_limits.clone())
            .with_cancel(runtime.cancel);
        if let (Some(rm), Some(rs)) = (&spec.raw.raw_model, &spec.raw.rescale) {
            req = req.with_raw(Arc::clone(rm), Arc::clone(rs));
        }
        req.warm_start.initial_basis = spec.warm_start.basis.clone();
        req.warm_start.initial_crossover = spec.warm_start.crossover;
        let res = pure_lp::solve_pure_lp(&req, cfg)?;
        if let Some(obs) = runtime.observer.as_deref_mut() {
            let total_work = runtime.prior_work.saturating_add(res.metrics.total_raw());
            if let Some(ref inc) = res.witnesses.incumbent {
                obs.on_event(&solve::ProgressEvent::Incumbent {
                    level: active_level,
                    objective: inc.candidate.active_value.clone(),
                    work_units: total_work,
                });
            }
            if let Some(ref bound) = res.witnesses.dual_bound {
                obs.on_event(&solve::ProgressEvent::Bound {
                    level: active_level,
                    bound: bound.clone(),
                    work_units: total_work,
                });
            }
        }
        return Ok(res);
    }

    let effective_execution =
        schedule::select_effective_execution(&spec.execution.execution, &cfg.control.work, problem);

    let mut init_clock =
        clock::WorkClock::new(clock::WorkerId::MAIN, cfg.control.work.family_weights());
    let (reduced_problem, postsolve_map, structure_store, presolve_infeasible) =
        level_state::run_initial_presolve(&spec, &mut init_clock, runtime.cancel)?;
    let presolve_raw = init_clock.spent_raw();

    if presolve_infeasible {
        let res = level_state::early_presolve_result(
            cfg,
            init_clock,
            presolve_raw,
            solve::LevelVerdict::Infeasible,
            solve::StopReason::Completed,
        );
        #[cfg(feature = "vipr")]
        let res = level_state::attach_early_presolve_vipr(vipr_recorder.as_mut(), res)?;
        return Ok(res);
    }
    if clock::CancelToken::any_cancelled(runtime.cancel) {
        let res = level_state::early_presolve_result(
            cfg,
            init_clock,
            presolve_raw,
            solve::LevelVerdict::Unknown,
            solve::StopReason::Cancelled,
        );
        #[cfg(feature = "vipr")]
        let res = level_state::attach_early_presolve_vipr(vipr_recorder.as_mut(), res)?;
        return Ok(res);
    }
    if cfg
        .control
        .work
        .work_limit
        .is_some_and(|limit| presolve_raw >= limit)
    {
        let res = level_state::early_presolve_result(
            cfg,
            init_clock,
            presolve_raw,
            solve::LevelVerdict::Unknown,
            solve::StopReason::WorkLimit,
        );
        #[cfg(feature = "vipr")]
        let res = level_state::attach_early_presolve_vipr(vipr_recorder.as_mut(), res)?;
        return Ok(res);
    }

    let mut ctx = if let Some(ref ht) = spec.input.hold_table {
        let filtered = holds::filter_structure(&structure_store, ht, active_level);
        let mut base_validity = reduced_problem.validity();
        let entry_val = ht.level_entry_validity(active_level);
        base_validity = base_validity.join(entry_val).unwrap_or(base_validity);
        for h in &spec.input.held_limits {
            let after_h = level::View::new(h.level(), level::Position::Earlier).after();
            base_validity = base_validity.join(after_h).unwrap_or(base_validity);
        }
        state::LevelContext::with_filtered_structure(
            reduced_problem,
            Arc::clone(problem),
            postsolve_map,
            filtered,
            active_level,
            spec.input.held_limits.clone(),
        )
        .with_exact_held_limits(spec.input.exact_held_limits.clone())
        .with_base_validity(base_validity)
    } else {
        state::LevelContext::new(
            reduced_problem,
            Arc::clone(problem),
            postsolve_map,
            &structure_store,
            active_level,
            spec.input.held_limits.clone(),
        )
        .with_exact_held_limits(spec.input.exact_held_limits.clone())
    };
    if let (Some(rm), Some(rs)) = (&spec.raw.raw_model, &spec.raw.rescale) {
        ctx = ctx.with_raw(Arc::clone(rm), Arc::clone(rs));
    }
    let ctx_arc = Arc::new(ctx);

    let mut shared_state = state::SharedState::new(ctx_arc.problems.problem.columns().len(), cfg)
        .with_active_level(ctx_arc.objective.active_level);
    if presolve_raw > 0 {
        let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
        d.record_phase(metrics::Phase::Presolve, presolve_raw);
        d.work.clock_delta = Some(init_clock.take_delta());
        shared_state.metrics.merge_delta(d);
    }

    let mut runner = barrier::BarrierRunner::new(
        effective_execution,
        spec.execution.solve_id,
        &ctx_arc,
        0,
        cfg,
    )?;

    let arc_cache = level_state::SharedArcCache::new(&shared_state);
    let mut st = level_state::LevelState {
        shared: level_state::SharedSearchState {
            ctx: ctx_arc,
            state: shared_state,
            cache: arc_cache,
        },
        root: level_state::RootSearchState {
            primals: None,
            last_node_primals: None,
            warm: level_state::LevelRootWarm::default(),
            status: level_state::RootStatusFlags::default(),
            observers: level_state::ObserverWatermarks::default(),
        },
        scheduler: level_state::SearchSchedulerState {
            policy: schedule::PolicyState::new(),
            paused_nodes: BTreeMap::new(),
            pending_sb: None,
            generation: 0,
            nodes_at_generation_start: 0,
        },
        proof: level_state::LevelProofState {
            #[cfg(feature = "vipr")]
            recorder: vipr_recorder,
            #[cfg(feature = "vipr")]
            root_claim: None,
        },
    };

    if let Some(ref inc) = spec.warm_start.incumbent {
        st.shared.state.offer_incumbent(inc.clone());
        level_state::refresh_after_incumbent(&spec, &mut st);
        level_state::emit_progress(&spec, &mut st, &mut runtime);
    }

    if cfg.search.symmetry.detection_point == types::SymmetryDetectionPoint::Root {
        level_state::maybe_detect_symmetry(&spec, &mut st);
    }

    if let Some(early) = root::run_root_stage(&spec, &mut st, &mut runner, &mut runtime)? {
        return level_state::finalize_with_vipr(&spec, &mut st, early);
    }

    let stop_reason = run_epoch_loop(&spec, &mut st, &mut runner, &mut runtime)?;
    let result = level_state::assemble_result(&spec, &mut st, stop_reason);
    level_state::finalize_with_vipr(&spec, &mut st, result)
}

fn run_epoch_loop(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    runtime: &mut solve::LevelRuntime<'_, '_, '_>,
) -> Result<solve::StopReason, solve::SolveError> {
    let cfg = &spec.execution.cfg;
    let num_workers = runner.num_workers();

    loop {
        if clock::CancelToken::any_cancelled(runtime.cancel) {
            return Ok(solve::StopReason::Cancelled);
        }
        if st.shared.state.tree.node_store.is_empty() && st.scheduler.pending_sb.is_none() {
            return Ok(solve::StopReason::Completed);
        }
        if level_state::work_limit_reached(spec, st) {
            return Ok(solve::StopReason::WorkLimit);
        }
        if st
            .shared
            .state
            .tree
            .node_store
            .is_over_hard_limit(&cfg.control.memory)
        {
            return Ok(solve::StopReason::MemoryLimit);
        }
        if level_state::is_gap_closed(st) && st.scheduler.pending_sb.is_none() {
            return Ok(solve::StopReason::Completed);
        }
        if st.root.status.verified_ray.is_some() && st.shared.state.incumbent.is_some() {
            return Ok(solve::StopReason::Completed);
        }

        level_state::maybe_detect_symmetry(spec, st);
        if level_state::work_limit_reached(spec, st) {
            return Ok(solve::StopReason::WorkLimit);
        }

        let inc_presence = if st.shared.state.incumbent.is_some() {
            heuristics::IncumbentPresence::Present
        } else {
            heuristics::IncumbentPresence::Absent
        };
        let root_point = if st.root.primals.is_some() && st.root.warm.basis.is_some() {
            heuristics::RootPointStatus::Available
        } else {
            heuristics::RootPointStatus::Absent
        };
        let nnz = schedule::problem_nnz(&st.shared.ctx.problems.problem);
        if let Some(deferred_plan) = schedule::plan_deferred_root_heuristics(
            cfg,
            &st.shared.state.metrics,
            nnz,
            st.scheduler.policy.heuristics.deferred_root,
            inc_presence,
            root_point,
        ) {
            st.scheduler.policy.heuristics.deferred_root = schedule::DeferredRootStage::Done;
            if !deferred_plan.roles.is_empty() {
                root_heuristics::dispatch_root_plan(
                    spec,
                    st,
                    runner,
                    &deferred_plan,
                    runtime.cancel,
                )?;
                level_state::emit_progress(spec, st, runtime);
                continue;
            }
        }

        if let Some(pending) = st.scheduler.pending_sb.take() {
            if let Some(stop) =
                commit::run_pending_strong_branch(spec, st, runner, runtime, pending)?
            {
                return Ok(stop);
            }
            continue;
        }

        let (plan, tasks_single) = if num_workers == 1 {
            let paused_flags = [
                if st
                    .scheduler
                    .paused_nodes
                    .contains_key(&clock::WorkerId::MAIN)
                {
                    epoch::PausedSbState::Paused
                } else {
                    epoch::PausedSbState::None
                },
            ];
            let submip_states = runner.paused_submip_states();
            let avail = epoch::EpochAvailability {
                num_workers: 1,
                paused_count: st.scheduler.paused_nodes.len(),
                worker_has_paused_sb: &paused_flags,
                worker_has_paused_submip: &submip_states,
                local_primals: st.root.last_node_primals.as_deref(),
            };
            let plan = epoch::plan_epoch(
                &st.scheduler.policy,
                &st.shared.state,
                &st.shared.state.metrics,
                &st.shared.ctx,
                cfg,
                st.root.primals.as_ref(),
                avail,
            );
            st.scheduler.policy.heuristics.next_heur_idx = plan.next_heur_idx;
            let single_task = plan.slots.first().map_or(schedule::EpochTask::Idle, |sp| {
                epoch_exec::materialize_slot_task(spec, st, sp, plan.directives.pop_strategy)
            });
            (plan, Some(single_task))
        } else {
            let paused_flags: Vec<epoch::PausedSbState> = (0..num_workers)
                .map(|w| {
                    let wid = clock::WorkerId::new(u16::try_from(w).unwrap_or(0));
                    if st.scheduler.paused_nodes.contains_key(&wid) {
                        epoch::PausedSbState::Paused
                    } else {
                        epoch::PausedSbState::None
                    }
                })
                .collect();
            let submip_states = runner.paused_submip_states();
            let avail = epoch::EpochAvailability {
                num_workers,
                paused_count: st.scheduler.paused_nodes.len(),
                worker_has_paused_sb: &paused_flags,
                worker_has_paused_submip: &submip_states,
                local_primals: st.root.last_node_primals.as_deref(),
            };
            let mut plan = epoch::plan_epoch(
                &st.scheduler.policy,
                &st.shared.state,
                &st.shared.state.metrics,
                &st.shared.ctx,
                cfg,
                st.root.primals.as_ref(),
                avail,
            );
            st.scheduler.policy.heuristics.next_heur_idx = plan.next_heur_idx;
            let mut heur_slot_used = false;
            for slot in &mut plan.slots {
                match slot {
                    epoch::SlotPlan::StartSubMip { .. } => {
                        if heur_slot_used {
                            *slot = epoch::SlotPlan::PopFrontier {
                                tree_heur: None,
                                shallow_sb: plan.directives.allow_shallow_sb,
                            };
                        } else {
                            heur_slot_used = true;
                        }
                    }
                    epoch::SlotPlan::PopFrontier { tree_heur, .. } => {
                        if tree_heur.is_some() {
                            if heur_slot_used {
                                *tree_heur = None;
                            } else {
                                heur_slot_used = true;
                            }
                        }
                    }
                    epoch::SlotPlan::ContinueSubMip { .. } => {
                        heur_slot_used = true;
                    }
                    epoch::SlotPlan::ResumePaused { .. } | epoch::SlotPlan::Idle => {}
                }
            }
            (plan, None)
        };
        let effective_node_cuts = schedule::effective_cut_families(
            &cfg.relaxation.cuts,
            &st.shared.ctx.problems.problem,
            &st.shared.ctx.problems.structure,
            schedule::CutScope::Node,
        );

        let (results, cache_sync) = match tasks_single {
            Some(schedule::EpochTask::ProcessNode { node, options }) => {
                let single_work_remaining = cfg
                    .control
                    .work
                    .work_limit
                    .map(|lim| lim.saturating_sub(st.shared.state.metrics.total_raw()));
                let root_point = if st.root.primals.is_some() {
                    heuristics::RootPointStatus::Available
                } else {
                    heuristics::RootPointStatus::Absent
                };
                let inc_presence = if st.shared.state.incumbent.is_some() {
                    heuristics::IncumbentPresence::Present
                } else {
                    heuristics::IncumbentPresence::Absent
                };
                let dive_strategy = st.scheduler.policy.dive_bandit.select(
                    root_point,
                    st.shared.state.metrics.nodes_processed(),
                    inc_presence,
                );
                #[cfg(feature = "vipr")]
                let vipr_snapshot = st
                    .proof
                    .recorder
                    .as_ref()
                    .map(|rec| rec.snapshot_for_nodes(&[Some(node.id)]))
                    .transpose()?;
                st.shared.cache.ensure_synced_for_dispatch(
                    &st.shared.state,
                    &st.shared.ctx.problems.problem,
                    st.shared.ctx.objective.active_level,
                );
                let delta_sync = st.shared.cache.delta_sync();
                let view = barrier::NodeEpochView {
                    env: barrier::EpochEnvView {
                        ctx: &st.shared.ctx,
                        cfg,
                        cancel: runtime.cancel,
                        single_work_remaining,
                        concurrency: barrier::EpochConcurrency::Inline,
                    },
                    snapshot: barrier::EpochSnapshotView {
                        committed_mem_bytes: st.shared.state.tree.node_store.tree_bytes(),
                        metrics: &st.shared.state.metrics,
                        incumbent_bound: st.shared.state.incumbent_objective(),
                        incumbent_values: st
                            .shared
                            .cache
                            .incumbent
                            .values
                            .as_deref()
                            .map(Vec::as_slice),
                        pseudocosts: &st.shared.state.tree.pseudocosts,
                        conflict_clauses: &st.shared.cache.learning.conflict_clauses,
                        clauses_rev: st.shared.cache.learning.clauses_rev,
                        global_fixings: &st.shared.cache.learning.global_fixings,
                        root_primals: st.root.primals.as_deref(),
                    },
                    cuts: barrier::EpochCutView {
                        pool: &st.shared.cache.cuts.cut_pool,
                        cut_scheduler: &st.shared.state.cuts.cut_scheduler,
                        shared: &st.shared.cache.cuts.shared_cuts,
                        rev: st.shared.cache.cuts.cuts_rev,
                        effective_node_cuts,
                    },
                    policy: barrier::EpochPolicyView {
                        allow_shallow_sb: plan.directives.allow_shallow_sb,
                        heur_mgr: &st.scheduler.policy.heur_mgr,
                        dive_strategy,
                        #[cfg(feature = "vipr")]
                        vipr_snapshot: vipr_snapshot.as_ref(),
                    },
                };
                let res =
                    runner.run_inline_node_with_sync(&view, node, options, Some(&delta_sync))?;
                (vec![res], commit::CacheSyncScope::SkipPseudocost)
            }
            Some(single_task) => {
                st.shared.cache.refresh_pseudocosts(&st.shared.state);
                let tasks = vec![single_task];
                let res = epoch_exec::run_epoch_dispatch(
                    spec,
                    st,
                    runner,
                    barrier::EpochDispatchPlan {
                        tasks: tasks.clone(),
                        allow_shallow_sb: plan.directives.allow_shallow_sb,
                        effective_node_cuts,
                    },
                    runtime.cancel,
                )?;
                if clock::CancelToken::any_cancelled(runtime.cancel) && res.is_empty() {
                    for task in tasks {
                        if let schedule::EpochTask::ProcessNode { node, .. } = task {
                            let _ = st
                                .shared
                                .state
                                .tree
                                .node_store
                                .return_active(node.id, &cfg.control.memory);
                        }
                    }
                    return Ok(solve::StopReason::Cancelled);
                }
                (res, commit::CacheSyncScope::SkipPseudocost)
            }
            None => {
                let tasks = epoch_exec::materialize_epoch_tasks(spec, st, &plan);
                let res = epoch_exec::run_epoch_dispatch(
                    spec,
                    st,
                    runner,
                    barrier::EpochDispatchPlan {
                        tasks: tasks.clone(),
                        allow_shallow_sb: plan.directives.allow_shallow_sb,
                        effective_node_cuts,
                    },
                    runtime.cancel,
                )?;
                if clock::CancelToken::any_cancelled(runtime.cancel) && res.is_empty() {
                    for task in tasks {
                        if let schedule::EpochTask::ProcessNode { node, .. } = task {
                            let _ = st
                                .shared
                                .state
                                .tree
                                .node_store
                                .return_active(node.id, &cfg.control.memory);
                        }
                    }
                    return Ok(solve::StopReason::Cancelled);
                }
                (res, commit::CacheSyncScope::Full)
            }
        };

        #[cfg(feature = "vipr")]
        let mut results = results;
        #[cfg(feature = "vipr")]
        if let Some(ref mut rec) = st.proof.recorder {
            let fragments: Vec<stitch::WorkerProofFragment> = results
                .iter_mut()
                .filter_map(|r| r.vipr_fragment.take())
                .collect();
            rec.stitch_fragments(fragments)?;
        }

        #[cfg(feature = "vipr")]
        let prev_inc = st.shared.state.incumbent_objective().cloned();
        let pruned_ids = commit::commit_worker_results_scoped(spec, st, results, cache_sync)?;
        level_state::emit_progress(spec, st, runtime);
        #[cfg(feature = "vipr")]
        commit::close_vipr_pruned_leaves(st, prev_inc.as_ref(), pruned_ids)?;
        #[cfg(not(feature = "vipr"))]
        let _ = pruned_ids;

        if st
            .shared
            .state
            .tree
            .node_store
            .is_over_hard_limit(&cfg.control.memory)
        {
            return Ok(solve::StopReason::MemoryLimit);
        }

        if let Some(stop) =
            epoch_exec::evaluate_and_run_barrier_restart(spec, st, runner, runtime.cancel)?
        {
            return Ok(stop);
        }
    }
}
