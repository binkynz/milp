//! Epoch task materialization, restart execution, and worker dispatch helpers.

use std::sync::Arc;

use milp_core::clock;
use milp_core::model::level;

use crate::config::types;
use crate::metrics;
use crate::node::store;
use crate::primal::submip;
use crate::schedule::{self, epoch, heuristics, restart};
use crate::solve::{self, barrier, holds, level_state};

pub(crate) fn materialize_epoch_tasks(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    plan: &epoch::EpochPlan,
) -> Vec<schedule::EpochTask> {
    let mut tasks = Vec::with_capacity(plan.slots.len());
    for slot in &plan.slots {
        tasks.push(materialize_slot_task(
            spec,
            st,
            slot,
            plan.directives.pop_strategy,
        ));
    }

    tasks
}

pub(crate) fn materialize_slot_task(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    slot: &epoch::SlotPlan,
    pop_strategy: store::PopStrategy,
) -> schedule::EpochTask {
    let cfg = &spec.execution.cfg;
    match slot {
        epoch::SlotPlan::ResumePaused {
            worker,
            tree_cuts: _,
            shallow_sb,
        } => {
            if let Some(paused_rec) = st.scheduler.paused_nodes.remove(worker) {
                let _ = st
                    .shared
                    .state
                    .tree
                    .node_store
                    .resume_paused(*worker, paused_rec.clone());
                let run_cuts = epoch::should_run_tree_cuts(
                    cfg,
                    &st.shared.state.metrics,
                    paused_rec.tree.depth,
                );
                schedule::EpochTask::ProcessNode {
                    node: paused_rec,
                    options: schedule::NodeTaskOptions {
                        entry_mode: schedule::NodeEntryMode::Resumed,
                        tree_cuts: if run_cuts {
                            schedule::TreeCutDirective::Separate
                        } else {
                            schedule::TreeCutDirective::Skip
                        },
                        tree_heur: None,
                        shallow_sb: *shallow_sb,
                    },
                }
            } else {
                schedule::EpochTask::Idle
            }
        }
        epoch::SlotPlan::ContinueSubMip { budget_raw, cutoff } => {
            schedule::EpochTask::SubMipChunk {
                spec: schedule::SubMipTaskSpec {
                    kind: submip::SubMipKind::Rins,
                    relaxed: st.root.primals.clone(),
                    incumbent: None,
                    budget_raw: *budget_raw,
                },
                cutoff: *cutoff,
            }
        }
        epoch::SlotPlan::StartSubMip {
            spec: submip_spec,
            cutoff,
        } => schedule::EpochTask::SubMipChunk {
            spec: submip_spec.clone(),
            cutoff: *cutoff,
        },
        epoch::SlotPlan::PopFrontier {
            tree_heur,
            shallow_sb,
        } => {
            if let Some(node) = st
                .shared
                .state
                .tree
                .node_store
                .pop_next_with(&cfg.control.memory, pop_strategy)
            {
                let run_cuts =
                    epoch::should_run_tree_cuts(cfg, &st.shared.state.metrics, node.tree.depth);
                schedule::EpochTask::ProcessNode {
                    node,
                    options: schedule::NodeTaskOptions {
                        entry_mode: schedule::NodeEntryMode::Fresh,
                        tree_cuts: if run_cuts {
                            schedule::TreeCutDirective::Separate
                        } else {
                            schedule::TreeCutDirective::Skip
                        },
                        tree_heur: *tree_heur,
                        shallow_sb: *shallow_sb,
                    },
                }
            } else {
                schedule::EpochTask::Idle
            }
        }
        epoch::SlotPlan::Idle => schedule::EpochTask::Idle,
    }
}

pub(crate) fn evaluate_and_run_barrier_restart(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    cancel: Option<&clock::CancelToken>,
) -> Result<Option<solve::StopReason>, solve::SolveError> {
    let cfg = &spec.execution.cfg;
    match restart::evaluate_restart(
        cfg,
        &st.shared.state,
        &st.shared.state.metrics,
        &st.shared.ctx,
        st.scheduler.policy.restarts.done,
        st.scheduler.policy.restarts.last_nodes,
    ) {
        restart::RestartDecision::None => Ok(None),
        restart::RestartDecision::Apply(scope) => {
            if scope == types::RestartScope::CleanFrontier {
                for (wid, rec) in std::mem::take(&mut st.scheduler.paused_nodes) {
                    let _ = st.shared.state.tree.node_store.return_paused_to_frontier(
                        wid,
                        rec,
                        &cfg.control.memory,
                    );
                }
                st.scheduler.pending_sb = None;
            }
            let remaining_work = cfg
                .control
                .work
                .work_limit
                .map(|limit| limit.saturating_sub(st.shared.state.metrics.total_raw()));
            let r_out = restart::execute_restart(
                scope,
                cfg,
                &st.shared.ctx,
                &mut st.shared.state,
                remaining_work,
                cancel,
            );
            st.scheduler.policy.restarts.done = st.scheduler.policy.restarts.done.saturating_add(1);
            st.scheduler.policy.restarts.last_nodes = st.shared.state.metrics.nodes_processed();
            match r_out {
                restart::RestartOutcome::ProvenInfeasible {
                    presolve_raw,
                    clock_delta,
                } => {
                    let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
                    d.record_phase(metrics::Phase::RestartLexHandoff, presolve_raw);
                    d.work.clock_delta = Some(clock_delta);
                    st.shared.state.metrics.merge_delta(d);
                    Ok(Some(solve::StopReason::Completed))
                }
                restart::RestartOutcome::Restarted {
                    mut new_ctx,
                    presolve_raw,
                    clock_delta,
                } => {
                    if let Some(ref ht) = spec.input.hold_table {
                        let base_struct = new_ctx.problems.structure.clone();
                        let active = new_ctx.objective.active_level;
                        let filtered = holds::filter_structure(&base_struct, ht, active);
                        let mut base_validity = new_ctx.problems.problem.validity();
                        let entry_val = ht.level_entry_validity(active);
                        base_validity = base_validity.join(entry_val).unwrap_or(base_validity);
                        for h in &new_ctx.objective.held_limits {
                            let after_h =
                                level::View::new(h.level(), level::Position::Earlier).after();
                            base_validity = base_validity.join(after_h).unwrap_or(base_validity);
                        }
                        new_ctx = Arc::new(
                            (*new_ctx)
                                .clone()
                                .with_hold_filtered(filtered, base_validity),
                        );
                    }
                    st.shared.ctx = new_ctx;
                    st.scheduler.generation = st.shared.state.tree.node_store.generation();
                    if scope == types::RestartScope::RestartRoot {
                        st.scheduler.nodes_at_generation_start =
                            st.shared.state.metrics.nodes_processed();
                        st.scheduler.paused_nodes.clear();
                        st.scheduler.pending_sb = None;
                        st.root.primals = None;
                        st.root.last_node_primals = None;
                        st.root.warm = level_state::LevelRootWarm::default();
                        st.shared.cache.clear_on_root_restart(
                            &st.shared.state,
                            st.shared.ctx.objective.active_level,
                        );
                        level_state::refresh_after_incumbent(spec, st);
                        runner.rebuild_slots(&st.shared.ctx, st.scheduler.generation, cfg)?;
                    }
                    let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
                    d.record_phase(metrics::Phase::RestartLexHandoff, presolve_raw);
                    d.work.clock_delta = Some(clock_delta);
                    st.shared.state.metrics.merge_delta(d);
                    Ok(None)
                }
            }
        }
    }
}

pub(crate) fn run_epoch_dispatch(
    spec: &solve::LevelSpec,
    st: &mut level_state::LevelState,
    runner: &mut barrier::BarrierRunner,
    dispatch_plan: barrier::EpochDispatchPlan,
    cancel: Option<&clock::CancelToken>,
) -> Result<Vec<barrier::WorkerEpochResult>, solve::SolveError> {
    if runner.num_workers() > 1 {
        runner.ensure_helper_slots(&st.shared.ctx, st.scheduler.generation, &spec.execution.cfg)?;
    }
    st.shared.cache.ensure_synced_for_dispatch(
        &st.shared.state,
        &st.shared.ctx.problems.problem,
        st.shared.ctx.objective.active_level,
    );
    let dispatched_nodes = dispatch_plan
        .tasks
        .iter()
        .filter(|t| matches!(t, schedule::EpochTask::ProcessNode { .. }))
        .count();
    let frontier_width = st
        .shared
        .state
        .tree
        .node_store
        .frontier_len()
        .saturating_add(st.scheduler.paused_nodes.len())
        .saturating_add(dispatched_nodes);
    let delta_sync = st
        .shared
        .cache
        .delta_sync_with_frontier(frontier_width, runner.num_workers());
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
    let single_work_remaining = if runner.num_workers() == 1 {
        spec.execution
            .cfg
            .control
            .work
            .work_limit
            .map(|lim| lim.saturating_sub(st.shared.state.metrics.total_raw()))
    } else {
        None
    };

    #[cfg(feature = "vipr")]
    let vipr_snapshot = if let Some(ref rec) = st.proof.recorder {
        let task_nodes: Vec<Option<store::NodeId>> = dispatch_plan
            .tasks
            .iter()
            .map(|t| match t {
                schedule::EpochTask::ProcessNode { node, .. } => Some(node.id),
                _ => None,
            })
            .collect();
        Some(Arc::new(rec.snapshot_for_nodes(&task_nodes)?))
    } else {
        None
    };

    let epoch_input = Arc::new(barrier::EpochInput {
        env: barrier::EpochEnv {
            ctx: Arc::clone(&st.shared.ctx),
            cfg: Arc::clone(&spec.execution.cfg),
            effective_workers: runner.num_workers(),
            runtime: barrier::EpochRuntimeControls {
                cancel: cancel.cloned(),
                single_work_remaining,
            },
        },
        snapshot: barrier::SearchSnapshot {
            state: barrier::EpochSharedState {
                metrics: st.shared.state.metrics.clone(),
                committed_mem_bytes: st.shared.state.tree.node_store.tree_bytes(),
                incumbent_bound: st.shared.state.incumbent_objective().cloned(),
                incumbent_values: st.shared.cache.incumbent.values.clone(),
            },
            tables: barrier::EpochTableSnapshot {
                pseudocosts: Arc::clone(&st.shared.cache.learning.pseudocosts),
                conflict_clauses: Arc::clone(&st.shared.cache.learning.conflict_clauses),
                clauses_rev: st.shared.cache.learning.clauses_rev,
                global_fixings: Arc::clone(&st.shared.cache.learning.global_fixings),
                root_primals: st.shared.cache.root_primals.clone(),
            },
            cuts: barrier::EpochCutSnapshot {
                cut_pool: Arc::clone(&st.shared.cache.cuts.cut_pool),
                cut_scheduler: st.shared.state.cuts.cut_scheduler.clone(),
                shared_cuts: Arc::clone(&st.shared.cache.cuts.shared_cuts),
                cuts_rev: st.shared.cache.cuts.cuts_rev,
            },
            policy: barrier::EpochPolicySnapshot {
                heur_mgr: st.scheduler.policy.heur_mgr.clone(),
                dive_strategy,
                #[cfg(feature = "vipr")]
                vipr_snapshot,
            },
        },
        plan: dispatch_plan,
    });

    runner.run_epoch_with_sync(epoch_input, Some(delta_sync))
}
