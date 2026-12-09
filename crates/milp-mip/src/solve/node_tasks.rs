//! Worker-slot node processing and cut synchronization.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use milp_core::model::level;
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, row_origin};
use milp_cuts::{cut, pool};
use milp_lp::node as lp_node;

use crate::metrics;
use crate::node::{self, branch, conflict, spawn, state, store, trail};
use crate::schedule::{self};
#[cfg(feature = "vipr")]
use crate::solve::commit;
use crate::solve::{self, barrier, tree_heur};
#[cfg(feature = "vipr")]
use crate::vipr::{self, leaf, stitch};

const MAX_LOCAL_NODES_WITH_INC: usize = 12;
const MAX_LOCAL_NODES_PRE_INC: usize = 5;

struct SingleNodeOutcome {
    out_incumbent: Option<state::IncumbentState>,
    spawned_nodes: Vec<store::NodeRecord>,
    paused_task: Option<store::PausedTask>,
    paused_node: Option<store::NodeRecord>,
    pending_sb: Option<schedule::PendingStrongBranch>,
    dive_outcomes: Vec<barrier::DiveOutcomeRecord>,
    emitted_cuts: Vec<cut::Cut>,
    last_node_primals: Option<Vec<f64>>,
}

struct NodeLoopTables<'a> {
    clauses: Option<&'a mut conflict::ConflictClauseStore>,
    cut_pool: Option<&'a mut pool::CutPool>,
    cancel: Option<&'a AtomicBool>,
}

#[cfg(feature = "vipr")]
type OptViprCtx<'a> = Option<(
    &'a stitch::ViprEpochSnapshot,
    stitch::FragmentActiveBounds,
    stitch::WorkerProofFragment,
)>;

#[cfg(test)]
pub(crate) fn process_node_in_epoch(
    slot: &mut barrier::WorkerSlot,
    node: store::NodeRecord,
    options: schedule::NodeTaskOptions,
    view: &barrier::NodeEpochView<'_>,
) -> Result<barrier::WorkerEpochResult, solve::SolveError> {
    process_node_in_epoch_with_sync(slot, node, options, view, None)
}

pub(crate) fn process_node_in_epoch_with_sync(
    slot: &mut barrier::WorkerSlot,
    mut node: store::NodeRecord,
    options: schedule::NodeTaskOptions,
    view: &barrier::NodeEpochView<'_>,
    sync: Option<&barrier::EpochDeltaSync>,
) -> Result<barrier::WorkerEpochResult, solve::SolveError> {
    let cancel_atomic = view.env.cancel.map(clock::CancelToken::as_atomic);
    sync_worker_cuts_with_sync(
        slot,
        view.env.ctx.objective.active_level,
        view.cuts.shared,
        view.cuts.rev,
        &node.tree.lineage,
        sync,
    )?;
    slot.state
        .policies
        .cut_scheduler
        .sync_from_coordinator(view.cuts.cut_scheduler);

    // Enforce distributed TreeMemoryLimit locally before branching children.
    if view.snapshot.committed_mem_bytes >= view.env.cfg.control.memory.limit.bytes() {
        let paused = store::PausedTask::new(
            slot.state.runtime.worker_id,
            node.id,
            node.bound.lower.clone(),
            node.tree.depth,
            node.tree.generation,
            store::PausedTaskKind::NodeLp,
        );
        let mut out = slot.state.flush_epoch_output();
        out.nodes.paused_task = Some(paused);
        let mut res = barrier::WorkerEpochResult::empty(out, slot.heur_delta);
        res.side.paused_node = Some(node);
        return Ok(res);
    }

    let has_inc = view.snapshot.incumbent_bound.is_some();
    let allow_pre_inc_batch =
        !has_inc && sync.is_some_and(|s| s.frontier_width >= s.effective_workers.max(1));
    let use_local_subtree = view.env.concurrency == barrier::EpochConcurrency::Parallel
        && !view.env.cfg.runtime.certified.is_on()
        && options.shallow_sb == schedule::ShallowSbDirective::Disabled
        && (has_inc || allow_pre_inc_batch);

    if use_local_subtree {
        return process_parallel_local_subtree(slot, node, options, view, sync, cancel_atomic);
    }

    #[cfg(feature = "vipr")]
    let mut vipr_ctx: OptViprCtx<'_> = match view.policy.vipr_snapshot {
        Some(snap) => {
            let global_bounds = snap
                .task_bounds(slot.state.runtime.worker_id)
                .ok_or(vipr::ViprError::UnknownReference)?;
            let frag_bounds = stitch::FragmentActiveBounds::from_global(global_bounds);
            let frag = stitch::WorkerProofFragment::new(slot.state.runtime.worker_id);
            Some((snap, frag_bounds, frag))
        }
        None => None,
    };

    let clauses_enabled = sync_worker_clauses_with_sync(slot, view, sync);
    let mut local_clauses =
        clauses_enabled.then(|| std::mem::take(&mut slot.clauses.local_clauses));
    let pre_clause_counts = local_clauses
        .as_ref()
        .map_or((0, 0), |c| (c.clause_count(), c.unit_count()));
    let need_cut_pool = options.tree_cuts == schedule::TreeCutDirective::Separate
        && view.env.cfg.relaxation.cuts.policy.enabled.is_on()
        && !view.env.cfg.runtime.certified.is_on();
    let mut local_cut_pool =
        need_cut_pool.then(|| pool::CutPool::fork_overlay(Arc::clone(view.cuts.pool)));

    let node_id = node.id;
    let step_res = {
        let mut tables = NodeLoopTables {
            clauses: local_clauses.as_mut(),
            cut_pool: local_cut_pool.as_mut(),
            cancel: cancel_atomic,
        };
        execute_node_step_once(
            slot,
            &mut node,
            options,
            view,
            sync,
            &mut tables,
            #[cfg(feature = "vipr")]
            &mut vipr_ctx,
        )
    };
    if let Some(clauses) = local_clauses {
        if (clauses.clause_count(), clauses.unit_count()) != pre_clause_counts {
            slot.clauses.clauses_dirty = true;
        }
        slot.clauses.local_clauses = clauses;
    }
    let step_out = step_res?;
    let pool_delta = local_cut_pool
        .as_ref()
        .map_or_else(pool::PoolDelta::new, |pool| {
            record_worker_overlay_pool_changes(&mut slot.cuts, pool)
        });
    let mut out = slot.state.flush_epoch_output();
    out.incumbent = step_out.out_incumbent;
    out.nodes.spawned = step_out.spawned_nodes;
    out.learning.cuts.pool_delta = pool_delta;
    out.learning.cuts.cuts = step_out.emitted_cuts;
    out.nodes.paused_task = step_out.paused_task;
    if out.nodes.paused_task.is_none() {
        out.nodes.completed.push(node_id);
    }

    #[cfg(feature = "vipr")]
    let vipr_fragment = vipr_ctx.and_then(|(_, _, f)| (!f.is_empty()).then_some(f));

    let mut res = barrier::WorkerEpochResult::empty(out, slot.heur_delta);
    res.side.pending_sb = step_out.pending_sb;
    res.side.paused_node = step_out.paused_node;
    res.side.last_node_primals = step_out.last_node_primals;
    res.heuristics.dive_outcomes = step_out.dive_outcomes;
    #[cfg(feature = "vipr")]
    {
        res.vipr_fragment = vipr_fragment;
    }

    Ok(res)
}

fn process_parallel_local_subtree(
    slot: &mut barrier::WorkerSlot,
    root_node: store::NodeRecord,
    options: schedule::NodeTaskOptions,
    view: &barrier::NodeEpochView<'_>,
    sync: Option<&barrier::EpochDeltaSync>,
    cancel_atomic: Option<&AtomicBool>,
) -> Result<barrier::WorkerEpochResult, solve::SolveError> {
    let clauses_enabled = sync_worker_clauses_with_sync(slot, view, sync);
    let mut local_clauses =
        clauses_enabled.then(|| std::mem::take(&mut slot.clauses.local_clauses));
    let pre_clause_counts = local_clauses
        .as_ref()
        .map_or((0, 0), |c| (c.clause_count(), c.unit_count()));
    let cut_sched = &view.env.cfg.relaxation.cuts.schedule;
    let need_cut_pool = view.env.cfg.relaxation.cuts.policy.enabled.is_on()
        && !view.env.cfg.runtime.certified.is_on()
        && cut_sched.node_rounds.get() > 0
        && root_node.tree.depth <= cut_sched.node_max_depth.get();
    let mut local_cut_pool =
        need_cut_pool.then(|| pool::CutPool::fork_overlay(Arc::clone(view.cuts.pool)));

    let root_id = root_node.id;
    let epoch_start_raw = slot.state.runtime.clock.spent_raw();
    let slice_target = view
        .env
        .cfg
        .control
        .work
        .slice
        .epoch_slice
        .get()
        .saturating_mul(node::PARALLEL_SLICE_MULTIPLIER);
    let mem_limit = view.env.cfg.control.memory.limit.bytes();

    let mut local_queue = vec![root_node];
    let mut local_nodes_run: usize = 0;
    let mut deactivated_batch_cuts: BTreeMap<row_origin::RowRef, validity::Validity> =
        BTreeMap::new();
    let mut accumulated_cuts = Vec::new();
    let mut dive_outcomes = Vec::new();
    let mut out_incumbent = None;
    let mut pending_sb = None;
    let mut last_node_primals = None;
    let mut root_paused: Option<(store::PausedTask, Option<store::NodeRecord>)> = None;

    let max_local_nodes = if view.snapshot.incumbent_bound.is_some() {
        MAX_LOCAL_NODES_WITH_INC
    } else {
        MAX_LOCAL_NODES_PRE_INC
    };
    let mut loop_err: Option<solve::SolveError> = None;
    while let Some(mut cur_node) = local_queue.pop() {
        if local_nodes_run > 0 {
            sync_subtree_node_cuts(
                &mut slot.state.relaxation.node_lp,
                view.env.ctx.objective.active_level,
                &cur_node.tree.lineage,
                &mut deactivated_batch_cuts,
            );
        }
        let cur_options = if local_nodes_run == 0 {
            options
        } else {
            let pending_tree_cuts = slot
                .state
                .pending
                .metrics
                .work
                .phase_raw
                .get(metrics::Phase::TreeCuts.index())
                .copied()
                .unwrap_or(0);
            let cum_tree_cuts = view
                .snapshot
                .metrics
                .phase_raw(metrics::Phase::TreeCuts)
                .saturating_add(pending_tree_cuts);
            let cum_node_lp = view
                .snapshot
                .metrics
                .node_lp_raw()
                .saturating_add(slot.state.pending.metrics.work.node_lp_raw);
            let lp_floor = view.env.cfg.search.heur.pace.lp_floor.get();
            let total_processed = view
                .snapshot
                .metrics
                .nodes_processed()
                .saturating_add(u64::try_from(local_nodes_run).unwrap_or(u64::MAX));
            let work_denom = u64::from(cut_sched.node_work_share_denom.get());
            let work_floor = cut_sched.node_work_floor.get();
            let run_cuts = view.env.cfg.relaxation.cuts.policy.enabled.is_on()
                && !view.env.cfg.runtime.certified.is_on()
                && cut_sched.node_rounds.get() > 0
                && cur_node.tree.depth <= cut_sched.node_max_depth.get()
                && total_processed >= cut_sched.node_min_processed.get()
                && cum_tree_cuts
                    <= (cum_node_lp.max(lp_floor) / work_denom).saturating_add(work_floor);
            schedule::NodeTaskOptions {
                tree_heur: None,
                tree_cuts: if run_cuts {
                    schedule::TreeCutDirective::Separate
                } else {
                    schedule::TreeCutDirective::Skip
                },
                ..options
            }
        };
        #[cfg(feature = "vipr")]
        let mut no_vipr: OptViprCtx<'_> = None;
        let step_res = {
            let mut tables = NodeLoopTables {
                clauses: local_clauses.as_mut(),
                cut_pool: local_cut_pool.as_mut(),
                cancel: cancel_atomic,
            };
            execute_node_step_once(
                slot,
                &mut cur_node,
                cur_options,
                view,
                sync,
                &mut tables,
                #[cfg(feature = "vipr")]
                &mut no_vipr,
            )
        };
        let step_out = match step_res {
            Ok(out) => out,
            Err(err) => {
                loop_err = Some(err);
                break;
            }
        };
        local_nodes_run = local_nodes_run.saturating_add(1);
        accumulated_cuts.extend(step_out.emitted_cuts);
        dive_outcomes.extend(step_out.dive_outcomes);
        if let Some(inc) = step_out.out_incumbent {
            out_incumbent = Some(inc);
        }
        if step_out.pending_sb.is_some() {
            pending_sb = step_out.pending_sb;
        }
        if step_out.last_node_primals.is_some() {
            last_node_primals = step_out.last_node_primals;
        }
        if let Some(task) = step_out.paused_task {
            if local_nodes_run == 1 {
                root_paused = Some((task, step_out.paused_node));
            } else if let Some(pnode) = step_out.paused_node {
                local_queue.push(pnode);
            }
            break;
        }

        let mut children = step_out.spawned_nodes;
        children.sort_by(|a, b| {
            b.bound
                .estimate
                .total_cmp(&a.bound.estimate)
                .then_with(|| b.id.cmp(&a.id))
        });
        local_queue.extend(children);

        let pending_bytes: u64 = local_queue
            .iter()
            .fold(0_u64, |acc, n| acc.saturating_add(n.declared_bytes()));
        if out_incumbent.is_some()
            || local_nodes_run >= max_local_nodes
            || slot
                .state
                .runtime
                .clock
                .spent_raw()
                .saturating_sub(epoch_start_raw)
                >= slice_target
            || pending_sb.is_some()
            || cancel_atomic.is_some_and(|c| c.load(Ordering::Acquire))
            || view
                .snapshot
                .committed_mem_bytes
                .saturating_add(pending_bytes)
                >= mem_limit
        {
            break;
        }
    }

    if let Some(clauses) = local_clauses {
        if (clauses.clause_count(), clauses.unit_count()) != pre_clause_counts {
            slot.clauses.clauses_dirty = true;
        }
        slot.clauses.local_clauses = clauses;
    }
    if let Some(err) = loop_err {
        return Err(err);
    }

    let pool_delta = local_cut_pool
        .as_ref()
        .map_or_else(pool::PoolDelta::new, |pool| {
            record_worker_overlay_pool_changes(&mut slot.cuts, pool)
        });

    let mut out = slot.state.flush_epoch_output();
    out.incumbent = out_incumbent;
    out.nodes.spawned = local_queue;
    out.learning.cuts.pool_delta = pool_delta;
    out.learning.cuts.cuts = accumulated_cuts;
    let mut side_paused = None;
    if let Some((task, pnode)) = root_paused {
        out.nodes.paused_task = Some(task);
        side_paused = pnode;
    } else {
        out.nodes.completed.push(root_id);
    }

    let mut res = barrier::WorkerEpochResult::empty(out, slot.heur_delta);
    res.side.pending_sb = pending_sb;
    res.side.paused_node = side_paused;
    res.side.last_node_primals = last_node_primals;
    res.heuristics.dive_outcomes = dive_outcomes;

    Ok(res)
}

fn execute_node_step_once(
    slot: &mut barrier::WorkerSlot,
    node: &mut store::NodeRecord,
    options: schedule::NodeTaskOptions,
    view: &barrier::NodeEpochView<'_>,
    sync: Option<&barrier::EpochDeltaSync>,
    loop_tables: &mut NodeLoopTables<'_>,
    #[cfg(feature = "vipr")] vipr_ctx: &mut OptViprCtx<'_>,
) -> Result<SingleNodeOutcome, solve::SolveError> {
    let cancel_atomic = loop_tables.cancel;
    let node_spec = node::NodeRunSpec {
        ctx: view.env.ctx,
        cfg: view.env.cfg,
        shared: node::NodeSharedSlice {
            global_fixings: sync.map_or(view.snapshot.global_fixings, |s| {
                s.compacted_fixings.as_slice()
            }),
            incumbent_bound: view.snapshot.incumbent_bound,
            topology: match view.env.concurrency {
                barrier::EpochConcurrency::Parallel => node::ExecutionTopology::Parallel,
                barrier::EpochConcurrency::Inline => node::ExecutionTopology::SingleWorker,
            },
            nodes_processed: view.snapshot.metrics.nodes_processed(),
        },
        limits: node::NodeRunLimits {
            slice_mode: node::SliceMode::Chunked,
            tree_cuts: match options.tree_cuts {
                schedule::TreeCutDirective::Separate => node::TreeCutsMode::On,
                schedule::TreeCutDirective::Skip => node::TreeCutsMode::Off,
            },
            effective_cut_families: view.cuts.effective_node_cuts,
            single_work_remaining: view.env.single_work_remaining,
        },
    };

    let barrier::WorkerSlot {
        state: worker,
        cuts,
        heur_delta,
        ..
    } = slot;

    let mut dive_outcomes = Vec::new();
    let mut pending_sb = None;
    let mut last_node_primals = None;
    #[cfg(feature = "vipr")]
    let node_id = node.id;

    let step_res = {
        let mut tables = node::NodeSolveTables {
            pseudocosts: view.snapshot.pseudocosts,
            clauses: loop_tables.clauses.as_deref_mut(),
            cut_pool: loop_tables.cut_pool.as_deref_mut(),
            cancel: cancel_atomic,
        };
        node::run_node_step(
            &node_spec,
            node,
            worker,
            &mut tables,
            |w, n_spec, n_rec, frac, n_tables| {
                if !view.env.cfg.runtime.certified.is_on() {
                    last_node_primals = Some(frac.lp.primals_approx.clone());
                }
                let heur_inc = if let Some(hid) = options.tree_heur
                    && !view.env.cfg.runtime.certified.is_on()
                {
                    let h_ctx = tree_heur::TreeHeuristicExec {
                        view,
                        relaxed: &frac.lp.primals_approx,
                        parent_basis: &frac.parent_basis,
                        cutoff: frac.lp.lp_cutoff,
                    };
                    tree_heur::run_tree_heuristic(w, heur_delta, hid, &h_ctx, &mut dive_outcomes)
                } else {
                    None
                };

                let rel_ppm = n_tables.pseudocosts.reliable_fraction_ppm(
                    &view.env.ctx.problems.problem,
                    view.env.cfg.search.branch.reliability.get(),
                );
                let sb_ticks = view
                    .snapshot
                    .metrics
                    .phase_raw(metrics::Phase::StrongBranching);
                let eff_lp = view
                    .snapshot
                    .metrics
                    .node_lp_raw()
                    .saturating_add(view.env.cfg.search.heur.pace.lp_floor.get());
                let nodes_processed = view
                    .snapshot
                    .metrics
                    .nodes_processed()
                    .saturating_add(w.pending.metrics.tree.processed);
                let budget_ctx =
                    branch::BranchBudgetContext::new(n_rec.tree.depth, rel_ppm, sb_ticks, eff_lp)
                        .with_pseudocost_backoff(n_tables.pseudocosts, nodes_processed);
                let budget = w
                    .policies
                    .branch_scheduler
                    .budget_for_node(&view.env.cfg.search.branch, budget_ctx);
                let ordered = w.policies.branch_scheduler.order_candidates(
                    &frac.candidates,
                    n_tables.pseudocosts,
                    view.env.cfg.search.branch.hybrid,
                );
                let sb_eligible = options.shallow_sb == schedule::ShallowSbDirective::Eligible;
                let sb_batch = if sb_eligible {
                    w.policies.branch_scheduler.prepare_probe_batch(
                        &view.env.cfg.search.branch,
                        &ordered,
                        n_tables.pseudocosts,
                        n_rec.tree.depth,
                        budget,
                    )
                } else {
                    Vec::new()
                };

                if sb_batch.len() >= 2
                    && matches!(view.env.concurrency, barrier::EpochConcurrency::Parallel)
                    && options.shallow_sb == schedule::ShallowSbDirective::Eligible
                {
                    let mut paused_copy = n_rec.clone();
                    paused_copy.bound.lower = frac.lp.node_lb.clone();
                    paused_copy.payload.basis = Some(frac.parent_basis.clone());
                    let task = store::PausedTask::new(
                        w.runtime.worker_id,
                        n_rec.id,
                        frac.lp.node_lb.clone(),
                        n_rec.tree.depth,
                        n_rec.tree.generation,
                        store::PausedTaskKind::StrongBranching,
                    );
                    pending_sb = Some(schedule::PendingStrongBranch {
                        node_state: schedule::PendingStrongBranchState {
                            worker: w.runtime.worker_id,
                            node: paused_copy.clone(),
                            dual_bound: frac.lp.node_lb.clone(),
                            parent_obj: frac.lp.objective_approx,
                        },
                        batch: schedule::PendingStrongBranchBatch {
                            parent_basis: frac.parent_basis,
                            ordered,
                            candidates: sb_batch,
                            budget,
                        },
                    });
                    return Ok(node::FractionalResolution::Paused {
                        task,
                        updated_node: paused_copy,
                        incumbent: heur_inc,
                        emitted_cuts: Vec::new(),
                    });
                }

                let parent_obj = frac.lp.objective_approx;
                let (children, pruned_cand) = spawn::branch_fractional_inline(
                    spawn::InlineBranchInput {
                        spec: n_spec,
                        node: n_rec,
                        frac,
                        pseudocosts: n_tables.pseudocosts,
                        budget,
                        ordered: Some(&ordered),
                        cancel: cancel_atomic,
                    },
                    w,
                );
                let _ = parent_obj;

                #[cfg(feature = "vipr")]
                if let Some((snap, frag_bounds, frag)) = vipr_ctx.as_mut() {
                    commit::record_spawn_fragment(
                        frag,
                        view.env.ctx,
                        snap,
                        frag_bounds,
                        n_rec.id,
                        commit::SpawnViprTarget {
                            spawned: &children,
                            pruned_cand,
                            allocator: &mut w.runtime.node_allocator,
                        },
                    )
                    .map_err(node::NodeStepError::Vipr)?;
                }
                #[cfg(not(feature = "vipr"))]
                let _ = pruned_cand;

                Ok(node::FractionalResolution::Branched {
                    children,
                    incumbent: heur_inc,
                    emitted_cuts: Vec::new(),
                })
            },
        )
    }?;

    for rref in step_res.applied_cut_refs {
        let is_newly_minted = match rref {
            row_origin::RowRef::Local(_) => true,
            row_origin::RowRef::Pool(pref) => view.cuts.pool.get(pref).is_none(),
            row_origin::RowRef::Conflict(_) | _ => false,
        };
        if is_newly_minted {
            cuts.local_cut_refs.insert(rref);
        }
    }

    let mut out_incumbent = None;
    let mut spawned_nodes = Vec::new();
    let mut paused_task = None;
    let mut paused_node = None;

    match step_res.kind {
        node::NodeStepKind::DomainCrossed => {
            spawn::record_node_clock_ops(worker, node, 0);
            #[cfg(feature = "vipr")]
            if let Some((_, frag_bounds, frag)) = vipr_ctx.as_mut() {
                let _ = leaf::derive_crossed_leaf_into_fragment(frag, frag_bounds, node_id)?;
            }
        }
        node::NodeStepKind::Narrowed => {
            spawn::record_node_clock_ops(worker, node, 0);
            #[cfg(feature = "vipr")]
            if vipr_ctx.is_some() {
                return Err(vipr::ViprError::NonCertifiableLeafLp("symmetry narrowed leaf").into());
            }
        }
        node::NodeStepKind::ClosedInfeasible => {
            spawn::record_node_clock_ops(worker, node, 0);
            #[cfg(feature = "vipr")]
            derive_node_fragment_leaf(
                vipr_ctx,
                view,
                node_id,
                vipr::CutoffUsage::Disabled,
                step_res.vipr_leaf_hint.as_ref(),
            )?;
        }
        node::NodeStepKind::ClosedCutoff
        | node::NodeStepKind::ClosedDominated
        | node::NodeStepKind::IntegralRejected => {
            spawn::record_node_clock_ops(worker, node, 0);
            #[cfg(feature = "vipr")]
            derive_node_fragment_leaf(
                vipr_ctx,
                view,
                node_id,
                vipr::CutoffUsage::Allowed,
                step_res.vipr_leaf_hint.as_ref(),
            )?;
        }
        node::NodeStepKind::IntegralAccepted {
            children,
            incumbent,
            lazy_cuts,
            ..
        } => {
            out_incumbent = incumbent;
            spawned_nodes = children;
            spawn::record_node_clock_ops(worker, node, spawned_nodes.len());
            #[cfg(feature = "vipr")]
            {
                if vipr_ctx.is_some() && lazy_cuts > 0 {
                    return Err(vipr::ViprError::CutsEnabled.into());
                }
                if spawned_nodes.is_empty() {
                    derive_node_fragment_leaf(
                        vipr_ctx,
                        view,
                        node_id,
                        vipr::CutoffUsage::Disabled,
                        step_res.vipr_leaf_hint.as_ref(),
                    )?;
                } else if let Some((snap, frag_bounds, frag)) = vipr_ctx.as_mut() {
                    commit::record_spawn_fragment(
                        frag,
                        view.env.ctx,
                        snap,
                        frag_bounds,
                        node_id,
                        commit::SpawnViprTarget {
                            spawned: &spawned_nodes,
                            pruned_cand: None,
                            allocator: &mut worker.runtime.node_allocator,
                        },
                    )?;
                }
            }
            #[cfg(not(feature = "vipr"))]
            let _ = lazy_cuts;
        }
        node::NodeStepKind::LazyReenqueue { child } => {
            #[cfg(feature = "vipr")]
            if vipr_ctx.is_some() {
                return Err(vipr::ViprError::CutsEnabled.into());
            }
            spawned_nodes.push(child);
            spawn::record_node_clock_ops(worker, node, 1);
        }
        node::NodeStepKind::FallbackBranched { children, .. } => {
            spawned_nodes = children;
            #[cfg(feature = "vipr")]
            if let Some((_, _, frag)) = vipr_ctx.as_mut() {
                commit::record_binary_branch_fragment(frag, node_id, &spawned_nodes)?;
            }
            spawn::record_node_clock_ops(worker, node, spawned_nodes.len());
        }
        node::NodeStepKind::Paused { task, updated_node } => {
            paused_task = Some(task);
            paused_node = Some(updated_node);
        }
        node::NodeStepKind::FractionalResolved { resolution } => match *resolution {
            node::FractionalResolution::Branched {
                children,
                incumbent,
                ..
            } => {
                out_incumbent = incumbent;
                spawned_nodes = children;
                spawn::record_node_clock_ops(worker, node, spawned_nodes.len());
            }
            node::FractionalResolution::Paused {
                task,
                updated_node,
                incumbent,
                ..
            } => {
                out_incumbent = incumbent;
                paused_task = Some(task);
                paused_node = Some(updated_node);
            }
        },
    }

    Ok(SingleNodeOutcome {
        out_incumbent,
        spawned_nodes,
        paused_task,
        paused_node,
        pending_sb,
        dive_outcomes,
        emitted_cuts: step_res.emitted_cuts,
        last_node_primals,
    })
}

#[cfg(feature = "vipr")]
fn derive_node_fragment_leaf(
    vipr_ctx: &mut OptViprCtx<'_>,
    view: &barrier::NodeEpochView<'_>,
    node_id: store::NodeId,
    cutoff_policy: vipr::CutoffUsage,
    hint: Option<&leaf::OwnedLeafHint>,
) -> Result<(), vipr::ViprError> {
    if let Some((snap, frag_bounds, frag)) = vipr_ctx.as_mut() {
        let _ = leaf::derive_exact_leaf_with_hint_into_fragment(
            frag,
            &leaf::FragmentLeafSpec {
                problem: &view.env.ctx.problems.problem,
                active_level: view.env.ctx.objective.active_level,
                snap,
                active_bounds: frag_bounds,
                node_id,
                cutoff_policy,
            },
            hint.map(leaf::OwnedLeafHint::as_hint),
        )?;
    }

    Ok(())
}

fn record_worker_overlay_pool_changes(
    cuts_state: &mut barrier::WorkerCutSync,
    pool: &pool::CutPool,
) -> pool::PoolDelta {
    let delta = pool.overlay_delta();
    for ov in &delta.overrides {
        let rref = row_origin::RowRef::Pool(ov.slot);
        if ov.evicted || !ov.life.is_active_in_lp() {
            if !cuts_state.locally_deactivated_globals.contains(&rref) {
                cuts_state.locally_deactivated_globals.push(rref);
            }
        } else {
            cuts_state
                .locally_deactivated_globals
                .retain(|existing| *existing != rref);
        }
    }

    delta
}

#[cfg(test)]
pub(crate) fn sync_worker_cuts(
    slot: &mut barrier::WorkerSlot,
    active_level: level::Id,
    shared_cuts: &[(row_origin::RowRef, cut::Cut)],
    cuts_rev: u64,
    lineage: &space_node::Lineage,
) -> Result<(), solve::SolveError> {
    sync_worker_cuts_with_sync(slot, active_level, shared_cuts, cuts_rev, lineage, None)
}

pub(crate) fn sync_worker_cuts_with_sync(
    slot: &mut barrier::WorkerSlot,
    active_level: level::Id,
    shared_cuts: &[(row_origin::RowRef, cut::Cut)],
    cuts_rev: u64,
    lineage: &space_node::Lineage,
    sync: Option<&barrier::EpochDeltaSync>,
) -> Result<(), solve::SolveError> {
    if !slot.cuts.local_cut_refs.is_empty() {
        let local_refs: Vec<row_origin::RowRef> =
            slot.cuts.local_cut_refs.iter().copied().collect();
        let _ = slot.state.relaxation.node_lp.deactivate_cuts(&local_refs);
        let _ = slot
            .state
            .relaxation
            .node_lp
            .forget_deactivated_cuts(&local_refs);
        slot.cuts.local_cut_refs.clear();
    }

    let has_branch_local = sync.map_or_else(
        || {
            slot.cuts.synced_has_branch_local
                || shared_cuts
                    .iter()
                    .any(|(_, c)| c.validity().region() != validity::Region::Global)
        },
        |s| s.has_branch_local_pool_cuts || slot.cuts.synced_has_branch_local,
    );

    if cuts_rev != 0 && slot.cuts.synced_cuts_rev == cuts_rev && !has_branch_local {
        if !slot.cuts.locally_deactivated_globals.is_empty() {
            let to_deactivate: Vec<row_origin::RowRef> = slot
                .cuts
                .locally_deactivated_globals
                .iter()
                .copied()
                .filter(|rref| {
                    slot.state.relaxation.node_lp.is_cut_deactivated(*rref) == Some(false)
                })
                .collect();
            if !to_deactivate.is_empty() {
                let _ = slot
                    .state
                    .relaxation
                    .node_lp
                    .deactivate_cuts(&to_deactivate);
            }
        }
        return Ok(());
    }

    if let Some(ds) = sync
        && !ds.has_branch_local_pool_cuts
        && !slot.cuts.synced_has_branch_local
        && slot.cuts.synced_cuts_rev > 0
        && slot.cuts.synced_cuts_rev < cuts_rev
        && slot.cuts.synced_cuts_rev >= ds.cuts_base_rev
        && cuts_rev == ds.cuts_rev
    {
        let mut net_removed: BTreeSet<row_origin::RowRef> = BTreeSet::new();
        let mut net_added: BTreeMap<row_origin::RowRef, cut::Cut> = BTreeMap::new();
        for delta in ds.cut_deltas.iter() {
            if delta.rev <= slot.cuts.synced_cuts_rev || delta.rev > cuts_rev {
                continue;
            }
            for &rref in &delta.removed_or_replaced {
                net_added.remove(&rref);
                net_removed.insert(rref);
            }
            for (rref, cut_entry) in &delta.added {
                net_added.insert(*rref, cut_entry.clone());
            }
        }

        slot.cuts
            .locally_deactivated_globals
            .retain(|rref| !net_removed.contains(rref));
        let parked_globals: BTreeSet<row_origin::RowRef> = slot
            .cuts
            .locally_deactivated_globals
            .iter()
            .copied()
            .collect();

        let mut to_deactivate = Vec::new();
        for &rref in &net_removed {
            if slot.state.relaxation.node_lp.is_cut_deactivated(rref) == Some(false) {
                to_deactivate.push(rref);
            }
        }
        for &rref in &parked_globals {
            if slot.state.relaxation.node_lp.is_cut_deactivated(rref) == Some(false) {
                to_deactivate.push(rref);
            }
        }
        if !to_deactivate.is_empty() {
            let _ = slot
                .state
                .relaxation
                .node_lp
                .deactivate_cuts(&to_deactivate);
        }
        let to_forget: Vec<row_origin::RowRef> = net_removed
            .iter()
            .copied()
            .filter(|rref| {
                net_added.contains_key(rref)
                    && slot.state.relaxation.node_lp.is_cut_deactivated(*rref) == Some(true)
            })
            .collect();
        if !to_forget.is_empty() {
            let _ = slot
                .state
                .relaxation
                .node_lp
                .forget_deactivated_cuts(&to_forget);
        }

        let mut to_reactivate = Vec::new();
        for (rref, cut_entry) in &net_added {
            if parked_globals.contains(rref)
                || !cut_entry.validity().reach().holds_at(active_level)
                || !cut_entry.validity().holds_along(lineage)
            {
                continue;
            }
            match slot.state.relaxation.node_lp.is_cut_deactivated(*rref) {
                Some(true) => to_reactivate.push(*rref),
                Some(false) => {}
                None => {
                    let _ = slot.state.relaxation.node_lp.append_cut(
                        cut_entry.terms(),
                        cut_entry.upper(),
                        cut_entry.validity(),
                        *rref,
                    );
                }
            }
        }
        if !to_reactivate.is_empty() {
            let _ = slot
                .state
                .relaxation
                .node_lp
                .reactivate_cuts(&to_reactivate);
        }
        slot.cuts.synced_cuts_rev = cuts_rev;
        slot.cuts.synced_has_branch_local = false;

        return Ok(());
    }

    let shared_refs: BTreeSet<row_origin::RowRef> =
        shared_cuts.iter().map(|(rref, _)| *rref).collect();
    slot.cuts
        .locally_deactivated_globals
        .retain(|rref| shared_refs.contains(rref));
    let parked_globals: BTreeSet<row_origin::RowRef> = slot
        .cuts
        .locally_deactivated_globals
        .iter()
        .copied()
        .collect();

    let mut to_deactivate = Vec::new();
    for ac in slot.state.relaxation.node_lp.active_cuts_list() {
        let is_pool_row = matches!(ac.row_ref, row_origin::RowRef::Pool(_));
        let keep = !slot.cuts.local_cut_refs.contains(&ac.row_ref)
            && !parked_globals.contains(&ac.row_ref)
            && (!is_pool_row || shared_refs.contains(&ac.row_ref))
            && ac.validity.reach().holds_at(active_level)
            && ac.validity.holds_along(lineage);
        if !keep {
            to_deactivate.push(ac.row_ref);
        }
    }
    if !to_deactivate.is_empty() {
        let _ = slot
            .state
            .relaxation
            .node_lp
            .deactivate_cuts(&to_deactivate);
    }

    let mut to_reactivate = Vec::new();
    for (rref, cut_entry) in shared_cuts {
        if parked_globals.contains(rref)
            || !cut_entry.validity().reach().holds_at(active_level)
            || !cut_entry.validity().holds_along(lineage)
        {
            continue;
        }
        match slot.state.relaxation.node_lp.is_cut_deactivated(*rref) {
            Some(true) => to_reactivate.push(*rref),
            Some(false) => {}
            None => {
                let _ = slot.state.relaxation.node_lp.append_cut(
                    cut_entry.terms(),
                    cut_entry.upper(),
                    cut_entry.validity(),
                    *rref,
                );
            }
        }
    }
    if !to_reactivate.is_empty() {
        let _ = slot
            .state
            .relaxation
            .node_lp
            .reactivate_cuts(&to_reactivate);
    }
    slot.cuts.synced_cuts_rev = cuts_rev;
    slot.cuts.synced_has_branch_local = shared_cuts
        .iter()
        .any(|(_, c)| c.validity().region() != validity::Region::Global);

    Ok(())
}

pub(super) fn sync_subtree_node_cuts(
    node_lp: &mut lp_node::NodeLp,
    active_level: level::Id,
    lineage: &space_node::Lineage,
    deactivated_batch_cuts: &mut BTreeMap<row_origin::RowRef, validity::Validity>,
) {
    let mut to_deactivate = Vec::new();
    for ac in node_lp.active_cuts_list() {
        if !ac.validity.reach().holds_at(active_level) || !ac.validity.holds_along(lineage) {
            to_deactivate.push(ac.row_ref);
            deactivated_batch_cuts.insert(ac.row_ref, ac.validity);
        }
    }
    if !to_deactivate.is_empty() {
        let _ = node_lp.deactivate_cuts(&to_deactivate);
    }

    let mut to_reactivate = Vec::new();
    for (&rref, &cut_validity) in deactivated_batch_cuts.iter() {
        if cut_validity.reach().holds_at(active_level)
            && cut_validity.holds_along(lineage)
            && node_lp.is_cut_deactivated(rref) == Some(true)
        {
            to_reactivate.push(rref);
        }
    }
    if !to_reactivate.is_empty() {
        let _ = node_lp.reactivate_cuts(&to_reactivate);
        for rref in to_reactivate {
            deactivated_batch_cuts.remove(&rref);
        }
    }
}

fn sync_worker_clauses_with_sync(
    slot: &mut barrier::WorkerSlot,
    view: &barrier::NodeEpochView<'_>,
    sync: Option<&barrier::EpochDeltaSync>,
) -> bool {
    let switches_on = view.env.cfg.search.conflict.switches.clauses.is_on()
        && !view.env.cfg.runtime.certified.is_on();
    if !switches_on {
        return false;
    }

    if let Some(ds) = sync {
        let clauses_enabled = !ds.clause_base.is_empty() || !ds.clause_deltas.is_empty();
        if !clauses_enabled {
            return false;
        }
        if slot.clauses.clauses_dirty
            || slot.clauses.synced_clauses_rev < ds.clause_base_rev
            || slot.clauses.synced_clauses_rev > ds.clauses_rev
        {
            slot.clauses.local_clauses = (*ds.clause_base).clone();
            slot.clauses.synced_clauses_rev = ds.clause_base_rev;
            slot.clauses.clauses_dirty = false;
        }
        let live_empty: BTreeSet<trail::ClauseId> = BTreeSet::new();
        for delta in ds.clause_deltas.iter() {
            if delta.rev <= slot.clauses.synced_clauses_rev || delta.rev > ds.clauses_rev {
                continue;
            }
            for rec in delta.records.iter() {
                let _ = slot.clauses.local_clauses.insert_with_lbd(
                    rec.lits.clone(),
                    rec.lbd,
                    rec.validity,
                    &live_empty,
                );
            }
        }
        slot.clauses.synced_clauses_rev = ds.clauses_rev;

        return true;
    }

    let clauses_enabled = !view.snapshot.conflict_clauses.is_empty();
    if !clauses_enabled {
        return false;
    }
    if slot.clauses.synced_clauses_rev != view.snapshot.clauses_rev || slot.clauses.clauses_dirty {
        slot.clauses.local_clauses = view.snapshot.conflict_clauses.clone();
        slot.clauses.synced_clauses_rev = view.snapshot.clauses_rev;
        slot.clauses.clauses_dirty = false;
    }

    true
}
