//! Per-worker epoch task execution with metered heuristics, cuts, and conflict sync.

#[cfg(feature = "vipr")]
use milp_cert::stitch;
use milp_core::{clock, invariant, space};
use milp_cuts::control;
use milp_cuts::control::tree_policy;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::{cert_policy, estimate, metrics};
use milp_model::policy;

use super::gating;
use super::snapshot;
use super::tree_heur_ctx;
use super::{cut_sync, live_dive, tree_heur};
use crate::branch::{self, eval, store, worker};
use crate::{self as search, commit, epoch};

/// Appends `records`, stamped with the work the worker has spent in this epoch so far.
fn push_found(
    found: &mut Vec<super::snapshot::FoundIncumbent>,
    records: impl IntoIterator<Item = search::IncumbentRecord>,
    clock: &clock::DetClock,
) {
    let found_sub_ticks = clock.unflushed_sub_ticks();
    found.extend(
        records
            .into_iter()
            .map(|record| super::snapshot::FoundIncumbent {
                record,
                found_sub_ticks,
            }),
    );
}

/// Computes a unique non-zero `u32` epoch generation for `(epoch_index, worker_index)`,
/// failing loudly instead of saturating and aliasing node IDs.
pub(super) fn compute_epoch_gen(
    epoch_index: u64,
    worker_index: usize,
) -> Result<u32, search::SearchError> {
    let worker_u64 = u64::try_from(worker_index).map_err(|_| search::SearchError::Invariant {
        detail: invariant::Error::new(&"node_tasks::execute::worker_index_overflow"),
    })?;
    let raw = epoch_index
        .checked_mul(1_024)
        .and_then(|v| v.checked_add(worker_u64))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| search::SearchError::Invariant {
            detail: invariant::Error::new(&"node_tasks::execute::epoch_gen_overflow"),
        })?;
    u32::try_from(raw).map_err(|_| search::SearchError::Invariant {
        detail: invariant::Error::new(&"node_tasks::execute::epoch_gen_overflow"),
    })
}

/// Executes a single worker's epoch assignment cleanly under `DetClock::push_frame_sub_ticks`,
/// synchronizing generation-stamped cuts, learned clauses, pseudocosts, and metered tree heuristics.
pub(crate) fn execute_worker_assignment(
    slot: &mut super::WorkerSlot,
    assignment: &epoch::WorkerEpochAssignment,
    view: &super::EpochSharedView,
    cancel: Option<&clock::CancelToken>,
) -> Result<super::WorkerTaskResult, search::SearchError> {
    let worker_id = assignment.worker_id;
    let epoch_gen = compute_epoch_gen(view.clock_ctx.epoch_index, worker_id.index())?;
    slot.state.runtime.node_allocator.reset_epoch(epoch_gen, 1);

    let mut heur_delta = scheduler::SchedulerDelta::new();
    let mut tree_delta = estimate::TreeDelta::default();
    let mut leaf_closure_proof = eval::LeafClosureProof::Proven;
    let mut spawned = Vec::new();
    let mut paused_task = None;
    let mut candidates = Vec::new();
    let mut separated_cuts = Vec::new();
    let mut last_primals = None;
    let mut frac_snapshot: Option<super::FractionalNodeSnapshot> = None;

    live_dive::sync_worker_local_pool_if_self_written(slot, view);
    cut_sync::sync_worker_pool_cuts_for_node(slot, view, assignment.node.as_ref())?;
    live_dive::sync_worker_epoch_state(slot, view);

    let active_node_id = assignment.node.as_ref().map(|n| n.id);
    #[cfg(feature = "vipr")]
    let mut vipr_frag = view
        .vipr
        .snapshot
        .as_ref()
        .map(|snap| snap.start_builder(worker_id, active_node_id));
    #[cfg(not(feature = "vipr"))]
    let _ = active_node_id;

    let cert_pol = cert_policy::CertificationPolicy::from_policy(view.mip_policy.cert);
    let ab = view.runtime.heur_scheduler.ablation_overrides();
    if slot.heur_suite.ablation_overrides() != ab {
        slot.heur_suite.set_ablation_overrides(ab.clone());
        slot.state.set_tree_cut_ablation_overrides(ab.clone());
    }
    match assignment.kind {
        search::EpochTaskKind::NodeBatch | search::EpochTaskKind::StrongBranchProbe => {
            if let Some(root_node) = assignment.node.clone() {
                let use_batch =
                    matches!(view.runtime.topology, worker::ExecutionTopology::Parallel)
                        && assignment.kind == search::EpochTaskKind::NodeBatch
                        && !cert_pol.emit_vipr_certificate;
                let batch_start = slot.state.runtime.clock.spent_sub_ticks();
                let mut local_queue = vec![root_node];
                let mut first_node_in_batch = true;
                let mut tree_heur_ran = false;
                let mut live_sched = live_dive::build_worker_live_scheduler(slot, view);
                let mut prev_node_id: Option<space::node::NodeId> = None;

                while let Some(mut node) = local_queue.pop() {
                    if slot.local_clauses.has_local_clauses()
                        && (prev_node_id.is_none() || node.tree.parent != prev_node_id)
                    {
                        let mut lineages: Vec<&space::node::Lineage> =
                            Vec::with_capacity(local_queue.len().saturating_add(1));
                        lineages.push(&node.tree.lineage);
                        for queued in &local_queue {
                            lineages.push(&queued.tree.lineage);
                        }
                        slot.local_clauses
                            .retain_for_open_lineages(view.ctx.objective.active_level, &lineages);
                    }
                    prev_node_id = Some(node.id);
                    let cuts_on_node = view.mip_policy.cuts.enabled.is_on()
                        && view.mip_policy.cuts.node_rounds.get() > 0
                        && !cert_pol.require_certified_cuts
                        && if first_node_in_batch {
                            assignment.apply_tree_cuts
                        } else {
                            let mut combined = view.clock_ctx.metrics.clone();
                            combined.merge_delta(&slot.state.pending.metrics);
                            epoch::tree_cuts_budget_allows_with_regime(
                                &combined,
                                &view.mip_policy.cuts,
                                Some(&view.runtime.search_regime),
                            ) && control::CutLoopController::is_node_eligible(
                                &tree_policy::TreeCutEligibilityInput::new(
                                    view.mip_policy.cuts,
                                    node.tree.depth,
                                    0,
                                )
                                .with_bounds(
                                    node.bound.lower.as_ref(),
                                    view.bounds.best_dual_bound.as_ref(),
                                    view.bounds.incumbent_bound.as_ref(),
                                )
                                .with_domination_mode(
                                    tree_policy::IncumbentDominationMode::StrictOnly,
                                )
                                .with_work(
                                    combined.phase_sub_ticks(metrics::Phase::NodeLp),
                                    combined.phase_sub_ticks(metrics::Phase::TreeCuts),
                                )
                                .with_regime(Some(view.runtime.search_regime)),
                                slot.state.tree_family_tracker(),
                            )
                            .is_eligible()
                        };
                    let tree_cuts_switch = if cuts_on_node {
                        if slot.cursors.local_pool_rev != view.tables.pool.rev {
                            if let Some(ref shared_pool) = view.tables.pool.table {
                                slot.local_pool.sync_from(shared_pool);
                                slot.cursors.local_pool_rev = view.tables.pool.rev;
                            } else {
                                live_dive::sync_worker_local_pool_if_self_written(slot, view);
                            }
                        }
                        policy::Switch::On
                    } else {
                        policy::Switch::Off
                    };
                    let node_stop_rem = view.clock_ctx.remaining_work_sub_ticks.map(|r| {
                        r.saturating_sub(
                            slot.state
                                .runtime
                                .clock
                                .spent_sub_ticks()
                                .saturating_sub(batch_start),
                        )
                    });
                    if node_stop_rem == Some(0) {
                        if first_node_in_batch {
                            paused_task = Some(epoch::PausedNodeRecord {
                                task: store::PausedTask::new(
                                    worker_id,
                                    node.id,
                                    node.bound.lower.clone(),
                                    node.tree.depth,
                                    node.tree.generation,
                                    store::PausedTaskKind::NodeLp,
                                ),
                                node,
                            });
                        } else {
                            local_queue.push(node);
                        }
                        break;
                    }
                    let spec = worker::NodeRunSpec {
                        ctx: &view.ctx,
                        global_fixings: view.bounds.global_fixings.as_slice(),
                        incumbent_bound: view.bounds.incumbent_bound.as_ref(),
                        incumbent_rank: view.bounds.incumbent_rank.as_ref(),
                        held_limits: view.bounds.held_limits.as_slice(),
                        topology: view.runtime.topology,
                        tree_cuts_enabled: tree_cuts_switch,
                        metrics: Some(&view.clock_ctx.metrics),
                        stop_sub_ticks: node_stop_rem,
                    };
                    let mut tables = worker::NodeStepTables {
                        clauses: Some(&mut slot.local_clauses),
                        cut_pool: tree_cuts_switch.is_on().then_some(&mut slot.local_pool),
                        cancel,
                    };

                    let node_lp_before = slot.state.pending.metrics.node_lp_sub_ticks;
                    let step_res =
                        match worker::run_node_step(&spec, &mut node, &mut slot.state, &mut tables)
                        {
                            Ok(res) => res,
                            Err(branch::BranchError::Stopped { .. }) => {
                                if first_node_in_batch {
                                    paused_task = Some(epoch::PausedNodeRecord {
                                        task: store::PausedTask::new(
                                            worker_id,
                                            node.id,
                                            node.bound.lower.clone(),
                                            node.tree.depth,
                                            node.tree.generation,
                                            store::PausedTaskKind::NodeLp,
                                        ),
                                        node,
                                    });
                                } else {
                                    local_queue.push(node);
                                }
                                break;
                            }
                            Err(err) => return Err(err.into()),
                        };
                    let node_lp_cost = slot
                        .state
                        .pending
                        .metrics
                        .node_lp_sub_ticks
                        .saturating_sub(node_lp_before);
                    if node_lp_cost > 0 {
                        slot.heur_suite.set_lp_cost_hint_sub_ticks(node_lp_cost);
                    }
                    let was_first_node = first_node_in_batch;
                    first_node_in_batch = false;
                    let is_branched =
                        matches!(step_res.kind, worker::NodeStepKind::Branched { .. });

                    if !step_res.emitted_cuts.is_empty() {
                        separated_cuts.extend(step_res.emitted_cuts);
                    }
                    if step_res.last_primals.is_some() {
                        last_primals = step_res.last_primals;
                    }

                    let mut found_candidate = false;
                    let mut step_paused = false;
                    match step_res.kind {
                        worker::NodeStepKind::IntegralAccepted {
                            incumbent,
                            children,
                            closure_proof,
                        } => {
                            if children.is_empty() {
                                leaf_closure_proof = leaf_closure_proof.combine(closure_proof);
                                epoch::mark_proven_leaf_sibling_explored(
                                    &node,
                                    closure_proof,
                                    &mut local_queue,
                                );
                            }
                            if let Some(rec) = super::incumbent_from_eval_candidate(
                                &view.ctx,
                                &incumbent.candidate,
                                heur::CandidateSource::Rounding,
                                None,
                                view.bounds.nodes_explored,
                                view.clock_ctx.level_sub_ticks_at_epoch_start,
                                search::Discovery::new(
                                    heur::ExecutionStage::Tree,
                                    metrics::Phase::NodeLp,
                                    view.clock_ctx.cumulative_sub_ticks_at_epoch_start,
                                ),
                            ) {
                                if let Some(crushed) =
                                    commit::crush_incumbent_for_pool(&view.ctx, &rec)
                                {
                                    let _ = slot
                                        .heur_suite
                                        .pool
                                        .insert(&view.ctx.problems.kernel_model, crushed);
                                }
                                push_found(&mut candidates, [rec], &slot.state.runtime.clock);
                                found_candidate = true;
                            }
                            tree_delta.record_step(
                                node.tree.depth,
                                children.iter().map(|c| c.tree.depth),
                            );
                            for child in children.into_iter().rev() {
                                local_queue.push(child);
                            }
                        }
                        // The re-solve stands in for the same node: nothing closes.
                        worker::NodeStepKind::LazyReenqueue { child } => {
                            local_queue.push(child);
                        }
                        worker::NodeStepKind::Branched { children, .. } => {
                            tree_delta.record_step(
                                node.tree.depth,
                                children.iter().map(|c| c.tree.depth),
                            );
                            for child in children.into_iter().rev() {
                                local_queue.push(child);
                            }
                        }
                        worker::NodeStepKind::Paused { task, updated_node } => {
                            step_paused = true;
                            if was_first_node {
                                paused_task = Some(epoch::PausedNodeRecord {
                                    task,
                                    node: updated_node,
                                });
                            } else {
                                local_queue.push(updated_node);
                            }
                        }
                        worker::NodeStepKind::IntegralRejected { closure_proof } => {
                            leaf_closure_proof = leaf_closure_proof.combine(closure_proof);
                            epoch::mark_proven_leaf_sibling_explored(
                                &node,
                                closure_proof,
                                &mut local_queue,
                            );
                            tree_delta.record_step(node.tree.depth, []);
                        }
                        worker::NodeStepKind::DomainCrossed
                        | worker::NodeStepKind::Narrowed
                        | worker::NodeStepKind::ClosedInfeasible
                        | worker::NodeStepKind::ClosedCutoff
                        | worker::NodeStepKind::ClosedDominated => {
                            epoch::mark_direct_sibling_explored(&node, &mut local_queue);
                            tree_delta.record_step(node.tree.depth, []);
                        }
                    }

                    if let Some(ref lb) = node.bound.lower {
                        let lb_f = lb.to_f64_lossy();
                        if lb_f.is_finite() {
                            slot.heur_runtime.last_dual_bound_f64 = Some(
                                slot.heur_runtime
                                    .last_dual_bound_f64
                                    .map_or(lb_f, |prev| prev.max(lb_f)),
                            );
                        }
                    }

                    if is_branched
                        && !step_paused
                        && let Some(ref primals) = last_primals
                        && snapshot::is_better_frac_snapshot_key(
                            node.tree.depth,
                            node.bound.lower.as_ref(),
                            frac_snapshot.as_ref(),
                        )
                    {
                        match frac_snapshot {
                            Some(ref mut fs) => {
                                fs.depth = node.tree.depth;
                                fs.primals.clear();
                                fs.primals.extend_from_slice(primals);
                                fs.lower_bound.clone_from(&node.bound.lower);
                                fs.local_boxes.capture_into(slot, view, &node);
                            }
                            None => {
                                frac_snapshot = Some(super::FractionalNodeSnapshot {
                                    depth: node.tree.depth,
                                    primals: primals.clone(),
                                    lower_bound: node.bound.lower.clone(),
                                    local_boxes: super::LazyNodeBoxes::capture(slot, view, &node),
                                });
                            }
                        }
                    }

                    let mut ran_dive_on_this_node = false;
                    if !tree_heur_ran && is_branched && !step_paused {
                        tree_heur_ran = true;
                        ran_dive_on_this_node = assignment
                            .tree_heur
                            .is_some_and(|r| matches!(r, heur::RuleFamily::Dive(_)));
                        let live_lp = if assignment.kind == search::EpochTaskKind::NodeBatch {
                            tree_heur_ctx::LiveLpAccess::ReuseWorkerLp
                        } else {
                            tree_heur_ctx::LiveLpAccess::Detached
                        };
                        let live_stop_cap = view.clock_ctx.remaining_work_sub_ticks.map(|r| {
                            r.saturating_sub(
                                slot.state
                                    .runtime
                                    .clock
                                    .spent_sub_ticks()
                                    .saturating_sub(batch_start),
                            )
                        });
                        let local_boxes = gating::assignment_needs_local_boxes(view, assignment)
                            .then(|| {
                                let boxes =
                                    tree_heur_ctx::build_node_local_boxes(slot, view, &node);
                                tree_heur_ctx::record_box_build(slot, view, &node);
                                boxes
                            });
                        let out = tree_heur::dispatch_worker_tree_heur(
                            slot,
                            view,
                            assignment,
                            tree_heur_ctx::TreeNodeHeurContext {
                                node_primals: last_primals.as_deref(),
                                node_lower_bound: node.bound.lower.as_ref(),
                                local_boxes: local_boxes.as_deref(),
                                live_lp,
                                stop_sub_ticks: live_stop_cap,
                            },
                            cancel,
                        )?;
                        heur_delta.merge(&out.heur_delta);
                        if !out.candidates.is_empty() {
                            found_candidate = true;
                        }
                        push_found(&mut candidates, out.candidates, &slot.state.runtime.clock);
                    }

                    if !ran_dive_on_this_node
                        && is_branched
                        && !step_paused
                        && !found_candidate
                        && view.mip_policy.heur.enabled.is_on()
                        && !cert_pol.emit_vipr_certificate
                        && let Some(ref node_primals) = last_primals
                    {
                        let live_stop_cap = view.clock_ctx.remaining_work_sub_ticks.map(|r| {
                            r.saturating_sub(
                                slot.state
                                    .runtime
                                    .clock
                                    .spent_sub_ticks()
                                    .saturating_sub(batch_start),
                            )
                        });
                        let live_out = live_dive::maybe_run_live_node_dive(
                            slot,
                            view,
                            &spec,
                            (&node, node_primals),
                            &mut live_sched,
                            live_stop_cap,
                            cancel,
                        )?;
                        heur_delta.merge(&live_out.heur_delta);
                        if !live_out.candidates.is_empty() {
                            found_candidate = true;
                            push_found(
                                &mut candidates,
                                live_out.candidates,
                                &slot.state.runtime.clock,
                            );
                        }
                    }

                    #[cfg(feature = "vipr")]
                    if let Some(ref mut frag) = vipr_frag
                        && paused_task.is_none()
                    {
                        cut_sync::record_node_step_vipr(
                            frag,
                            &view.ctx,
                            &view.mip_policy,
                            view.vipr.leaf_model.as_deref(),
                            &node,
                            &local_queue,
                            &mut slot.state.runtime.clock,
                        )?;
                    }

                    let batch_work_cap = if use_batch {
                        let mult = if view.bounds.incumbent_bound.is_some() {
                            super::PARALLEL_SLICE_MULTIPLIER
                        } else {
                            super::PARALLEL_SLICE_MULTIPLIER / 4
                        };
                        assignment.work_cap_sub_ticks.saturating_mul(mult)
                    } else {
                        assignment.work_cap_sub_ticks
                    };
                    if !use_batch
                        || found_candidate
                        || step_paused
                        || slot
                            .state
                            .runtime
                            .clock
                            .spent_sub_ticks()
                            .saturating_sub(batch_start)
                            >= batch_work_cap
                        || view.clock_ctx.remaining_work_sub_ticks.is_some_and(|rem| {
                            slot.state
                                .runtime
                                .clock
                                .spent_sub_ticks()
                                .saturating_sub(batch_start)
                                >= rem
                        })
                        || clock::CancelToken::any_cancelled(cancel)
                    {
                        break;
                    }
                }
                if slot.local_clauses.has_local_clauses() {
                    let mut lineages: Vec<&space::node::Lineage> = Vec::with_capacity(
                        local_queue
                            .len()
                            .saturating_add(usize::from(paused_task.is_some())),
                    );
                    for queued in &local_queue {
                        lineages.push(&queued.tree.lineage);
                    }
                    if let Some(ref paused) = paused_task {
                        lineages.push(&paused.node.tree.lineage);
                    }
                    slot.local_clauses
                        .retain_for_open_lineages(view.ctx.objective.active_level, &lineages);
                }
                spawned.extend(local_queue.into_iter().rev());
            }
        }
        search::EpochTaskKind::HeuristicRule(_) => {
            let avg_node_lp = view
                .clock_ctx
                .metrics
                .phase_sub_ticks(metrics::Phase::NodeLp)
                .checked_div(view.bounds.nodes_explored.max(1))
                .unwrap_or(0);
            let fallback_lp_hint = if avg_node_lp > 0 {
                avg_node_lp
            } else {
                view.clock_ctx
                    .metrics
                    .phase_sub_ticks(metrics::Phase::RootLp)
            };
            if fallback_lp_hint > 0 {
                slot.heur_suite.set_lp_cost_hint_sub_ticks(fallback_lp_hint);
            }
            let snap = view.primals.frac_snapshot.as_deref();
            let snap_boxes = gating::assignment_needs_local_boxes(view, assignment)
                .then(|| snap.map(|s| s.local_boxes.build(&mut slot.state.runtime.clock)))
                .flatten();
            let out = tree_heur::dispatch_worker_tree_heur(
                slot,
                view,
                assignment,
                tree_heur_ctx::TreeNodeHeurContext {
                    node_primals: snap.map(|s| s.primals.as_slice()),
                    node_lower_bound: snap.and_then(|s| s.lower_bound.as_ref()),
                    local_boxes: snap_boxes.as_deref(),
                    live_lp: tree_heur_ctx::LiveLpAccess::Detached,
                    stop_sub_ticks: view.clock_ctx.remaining_work_sub_ticks,
                },
                cancel,
            )?;
            heur_delta.merge(&out.heur_delta);
            push_found(&mut candidates, out.candidates, &slot.state.runtime.clock);
        }
    }

    let epoch_delta = slot.state.flush_epoch_output();
    let clock_delta = slot.state.runtime.clock.take_delta();

    let tree = super::snapshot::WorkerTreeOutput {
        spawned,
        paused_task,
        tree_delta,
    };
    let primal = super::snapshot::WorkerPrimalOutput {
        candidates,
        heur_delta,
        last_primals,
        frac_snapshot,
    };
    Ok(super::WorkerTaskResult {
        worker_id,
        epoch_delta,
        tree,
        primal,
        separated_cuts,
        leaf_closure_proof,
        clock_delta,
        #[cfg(feature = "vipr")]
        vipr_fragment: vipr_frag.map(stitch::FragmentBuilder::finish),
    })
}
