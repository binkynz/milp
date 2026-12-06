//! Worker-slot sub-MIP chunk stepping, node processing, cut sync, and VIPR spawn fragments.

#[cfg(feature = "vipr")]
use milp_core::domain;
use milp_core::model::level;
use milp_core::space::node as space_node;
use milp_core::{clock, row_origin};
use milp_cuts::cut;

use crate::metrics;
use crate::node::{self, candidate, spawn, store};
#[cfg(feature = "vipr")]
use crate::node::{branch, state};
use crate::primal::{self, neighborhood, submip};
use crate::schedule::{self, epoch, heuristics};
use crate::solve::{self, barrier, root_tasks, tree_heur};
#[cfg(feature = "vipr")]
use crate::vipr::{self, leaf, stitch};

pub(crate) fn run_submip_chunk_task(
    slot: &mut barrier::WorkerSlot,
    input: &barrier::EpochInput,
    spec: schedule::SubMipTaskSpec,
    cutoff: Option<i64>,
) -> Result<barrier::WorkerEpochResult, solve::SolveError> {
    let cancel_atomic = input
        .env
        .runtime
        .cancel
        .as_ref()
        .map(clock::CancelToken::as_atomic);
    let bounds = primal::active_bounds_vec(&input.env.ctx.problems.problem, &[]);
    let single_rem = if input.plan.tasks.len() == 1 {
        input
            .env
            .runtime
            .single_work_remaining
            .map(|r| r.saturating_sub(slot.state.runtime.clock.unflushed_raw()))
    } else {
        None
    };
    if slot.submip_session.is_none() && single_rem != Some(0) {
        let nspec = neighborhood::NeighborhoodSpec::new(
            &input.env.ctx.problems.problem,
            input.env.ctx.objective.active_level,
            &bounds,
            spec.kind,
        )
        .with_references(spec.relaxed.as_deref(), spec.incumbent.as_deref())
        .with_params(
            input.env.cfg.search.heur.submip.rins.floor_per_mille,
            input
                .env
                .cfg
                .search
                .heur
                .submip
                .neighborhood
                .local_branching_radius
                .get(),
            cutoff,
        );
        let total_budget = spec
            .budget_raw
            .max(input.env.cfg.control.work.slice.epoch_slice.get());
        slot.submip_session = submip::SubMipRunner::new().start_session_with_cancel(
            &nspec,
            &input.env.cfg,
            total_budget,
            cancel_atomic,
        );
    }

    let mut found_incumbent = None;
    let mut paused_submip = epoch::PausedSubMipState::None;
    let lp_raw = input.snapshot.state.metrics.node_lp_raw();
    if let Some(mut session) = slot.submip_session.take() {
        let step_out = {
            let mut limit_frame = slot
                .state
                .runtime
                .clock
                .push_frame(single_rem.unwrap_or(u64::MAX / 2));
            let out = session.step(limit_frame.clock_mut(), cancel_atomic);
            let _ = limit_frame.finish();
            out
        };
        let hid = root_tasks::submip_kind_to_heur_id(session.kind());
        match step_out {
            submip::SubMipStepOutcome::Yielded { spent_raw } => {
                slot.state
                    .pending
                    .metrics
                    .record_heur_lp(metrics::Phase::SubMip, spent_raw);
                slot.submip_session = Some(session);
                paused_submip = epoch::PausedSubMipState::Paused;
            }
            submip::SubMipStepOutcome::Found { point, spent_raw } => {
                slot.state
                    .pending
                    .metrics
                    .record_heur_lp(metrics::Phase::SubMip, spent_raw);
                let (inc, ev) = tree_heur::evaluate_heuristic_candidate(
                    &mut slot.state,
                    input,
                    metrics::Phase::SubMip,
                    candidate::CandidatePoint::ReducedIntegral(point),
                    cancel_atomic,
                );
                found_incumbent = inc;
                root_tasks::record_slot_heur_delta(
                    &mut slot.heur_delta,
                    hid,
                    session.total_spent_raw().saturating_add(ev),
                    lp_raw,
                    root_tasks::heur_outcome(
                        found_incumbent.as_ref(),
                        root_tasks::CandidateEmission::None,
                    ),
                );
            }
            submip::SubMipStepOutcome::Infeasible { spent_raw }
            | submip::SubMipStepOutcome::Exhausted { spent_raw } => {
                slot.state
                    .pending
                    .metrics
                    .record_heur_lp(metrics::Phase::SubMip, spent_raw);
                root_tasks::record_slot_heur_delta(
                    &mut slot.heur_delta,
                    hid,
                    session.total_spent_raw(),
                    lp_raw,
                    heuristics::HeuristicOutcome::NoProgress,
                );
            }
            submip::SubMipStepOutcome::Cancelled { spent_raw } => {
                slot.state
                    .pending
                    .metrics
                    .record_heur_lp(metrics::Phase::SubMip, spent_raw);
                slot.submip_session = Some(session);
                paused_submip = epoch::PausedSubMipState::Paused;
            }
        }
    } else {
        let hid = root_tasks::submip_kind_to_heur_id(spec.kind);
        let fail_cost = input
            .env
            .cfg
            .control
            .work
            .slice
            .grain
            .get()
            .max(schedule::HEUR_BUDGET_FLOOR_CAP);
        slot.state
            .runtime
            .clock
            .record(clock::CounterFamily::Scan, fail_cost);
        slot.state
            .pending
            .metrics
            .record_phase(metrics::Phase::SubMip, fail_cost);
        root_tasks::record_slot_heur_delta(
            &mut slot.heur_delta,
            hid,
            fail_cost,
            lp_raw,
            heuristics::HeuristicOutcome::NoProgress,
        );
    }

    let mut out = slot.state.flush_epoch_output();
    out.incumbent = found_incumbent;
    let mut res = barrier::WorkerEpochResult::empty(out, slot.heur_delta);
    res.side.paused_submip = paused_submip;

    Ok(res)
}

pub(crate) fn process_node_in_epoch(
    slot: &mut barrier::WorkerSlot,
    mut node: store::NodeRecord,
    options: schedule::NodeTaskOptions,
    view: &barrier::NodeEpochView<'_>,
) -> Result<barrier::WorkerEpochResult, solve::SolveError> {
    let cancel_atomic = view.env.cancel.map(clock::CancelToken::as_atomic);
    sync_worker_cuts(
        slot,
        view.env.ctx.objective.active_level,
        view.cuts.shared,
        view.cuts.rev,
        &node.tree.lineage,
    )?;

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

    #[cfg(feature = "vipr")]
    let mut vipr_ctx = match view.policy.vipr_snapshot {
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

    let mut local_clauses = (!view.snapshot.conflict_clauses.is_empty()
        && view.env.cfg.search.conflict.switches.clauses.is_on()
        && !view.env.cfg.runtime.certified.is_on())
    .then(|| view.snapshot.conflict_clauses.clone());
    let need_cut_pool = options.tree_cuts == schedule::TreeCutDirective::Separate
        && view.env.cfg.relaxation.cuts.policy.enabled.is_on()
        && !view.env.cfg.runtime.certified.is_on();
    let mut local_cut_pool = need_cut_pool.then(|| view.cuts.pool.clone());

    let node_spec = node::NodeRunSpec {
        ctx: view.env.ctx,
        cfg: view.env.cfg,
        shared: node::NodeSharedSlice {
            global_fixings: view.snapshot.global_fixings,
            incumbent_bound: view.snapshot.incumbent_bound,
            topology: match view.env.concurrency {
                barrier::EpochConcurrency::Parallel => node::ExecutionTopology::Parallel,
                barrier::EpochConcurrency::Inline => node::ExecutionTopology::SingleWorker,
            },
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
    let node_id = node.id;

    let step_res = {
        let mut tables = node::NodeSolveTables {
            pseudocosts: view.snapshot.pseudocosts,
            clauses: local_clauses.as_mut(),
            cut_pool: local_cut_pool.as_mut(),
            cancel: cancel_atomic,
        };
        node::run_node_step(
            &node_spec,
            &mut node,
            worker,
            &mut tables,
            |w, n_spec, n_rec, frac, n_tables| {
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
                let budget = w.policies.branch_scheduler.budget_for_depth(
                    &view.env.cfg.search.branch,
                    n_rec.tree.depth,
                    rel_ppm,
                    sb_ticks,
                    eff_lp,
                );
                let ordered = w.policies.branch_scheduler.order_candidates(
                    &frac.candidates,
                    n_tables.pseudocosts,
                    view.env.cfg.search.branch.hybrid,
                );
                let sb_eligible = options.shallow_sb == schedule::ShallowSbDirective::Eligible
                    || view.policy.allow_shallow_sb == schedule::ShallowSbDirective::Eligible;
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

                if !sb_batch.is_empty()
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
                    n_spec,
                    n_rec,
                    frac,
                    w,
                    n_tables.pseudocosts,
                    budget,
                    cancel_atomic,
                );
                let _ = parent_obj;

                #[cfg(feature = "vipr")]
                if let Some((snap, ref frag_bounds, ref mut frag)) = vipr_ctx {
                    record_spawn_fragment(
                        frag,
                        view.env.ctx,
                        snap,
                        frag_bounds,
                        n_rec.id,
                        SpawnViprTarget {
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

    cuts.local_cut_refs.extend(step_res.applied_cut_refs);

    let mut out_incumbent = None;
    let mut spawned_nodes = Vec::new();
    let mut paused_task = None;
    let mut paused_node = None;

    match step_res.kind {
        node::NodeStepKind::DomainCrossed => {
            spawn::record_node_clock_ops(worker, &node, 0);
            #[cfg(feature = "vipr")]
            if let Some((_, ref frag_bounds, ref mut frag)) = vipr_ctx {
                let _ = leaf::derive_crossed_leaf_into_fragment(frag, frag_bounds, node_id)?;
            }
        }
        node::NodeStepKind::ClosedInfeasible => {
            spawn::record_node_clock_ops(worker, &node, 0);
            #[cfg(feature = "vipr")]
            if let Some((snap, ref frag_bounds, ref mut frag)) = vipr_ctx {
                let _ = leaf::derive_exact_leaf_into_fragment(
                    frag,
                    &view.env.ctx.problems.problem,
                    view.env.ctx.objective.active_level,
                    snap,
                    frag_bounds,
                    node_id,
                    vipr::CutoffUsage::Disabled,
                )?;
            }
        }
        node::NodeStepKind::ClosedCutoff
        | node::NodeStepKind::ClosedDominated
        | node::NodeStepKind::IntegralRejected => {
            spawn::record_node_clock_ops(worker, &node, 0);
            #[cfg(feature = "vipr")]
            if let Some((snap, ref frag_bounds, ref mut frag)) = vipr_ctx {
                let _ = leaf::derive_exact_leaf_into_fragment(
                    frag,
                    &view.env.ctx.problems.problem,
                    view.env.ctx.objective.active_level,
                    snap,
                    frag_bounds,
                    node_id,
                    vipr::CutoffUsage::Allowed,
                )?;
            }
        }
        node::NodeStepKind::IntegralAccepted {
            children,
            incumbent,
            lazy_cuts,
            ..
        } => {
            out_incumbent = incumbent;
            spawned_nodes = children;
            spawn::record_node_clock_ops(worker, &node, spawned_nodes.len());
            #[cfg(feature = "vipr")]
            if let Some((snap, ref frag_bounds, ref mut frag)) = vipr_ctx {
                if lazy_cuts > 0 {
                    return Err(vipr::ViprError::CutsEnabled.into());
                }
                if spawned_nodes.is_empty() {
                    let _ = leaf::derive_exact_leaf_into_fragment(
                        frag,
                        &view.env.ctx.problems.problem,
                        view.env.ctx.objective.active_level,
                        snap,
                        frag_bounds,
                        node_id,
                        vipr::CutoffUsage::Disabled,
                    )?;
                } else {
                    record_spawn_fragment(
                        frag,
                        view.env.ctx,
                        snap,
                        frag_bounds,
                        node_id,
                        SpawnViprTarget {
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
            spawn::record_node_clock_ops(worker, &node, 1);
        }
        node::NodeStepKind::FallbackBranched { children, .. } => {
            spawned_nodes = children;
            #[cfg(feature = "vipr")]
            if let Some((_, _, ref mut frag)) = vipr_ctx {
                record_binary_branch_fragment(frag, node_id, &spawned_nodes)?;
            }
            spawn::record_node_clock_ops(worker, &node, spawned_nodes.len());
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
                spawn::record_node_clock_ops(worker, &node, spawned_nodes.len());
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

    let mut out = worker.flush_epoch_output();
    out.incumbent = out_incumbent;
    out.nodes.spawned = spawned_nodes;
    out.learning.cuts.cuts = step_res.emitted_cuts;
    out.nodes.paused_task = paused_task;
    if out.nodes.paused_task.is_none() {
        out.nodes.completed.push(node_id);
    }

    #[cfg(feature = "vipr")]
    let vipr_fragment = vipr_ctx.and_then(|(_, _, f)| (!f.is_empty()).then_some(f));

    let mut res = barrier::WorkerEpochResult::empty(out, *heur_delta);
    res.side.pending_sb = pending_sb;
    res.side.paused_node = paused_node;
    res.heuristics.dive_outcomes = dive_outcomes;
    #[cfg(feature = "vipr")]
    {
        res.vipr_fragment = vipr_fragment;
    }

    Ok(res)
}

pub(crate) fn sync_worker_cuts(
    slot: &mut barrier::WorkerSlot,
    active_level: level::Id,
    shared_cuts: &[(row_origin::RowRef, cut::Cut)],
    cuts_rev: u64,
    lineage: &space_node::Lineage,
) -> Result<(), solve::SolveError> {
    if !slot.cuts.local_cut_refs.is_empty() {
        let local_refs: Vec<row_origin::RowRef> =
            slot.cuts.local_cut_refs.iter().copied().collect();
        let _ = slot
            .state
            .relaxation
            .node_lp
            .forget_deactivated_cuts(&local_refs);
        slot.cuts.local_cut_refs.clear();
    }
    if cuts_rev != 0 && slot.cuts.synced_cuts_rev == cuts_rev {
        return Ok(());
    }

    let mut to_deactivate = Vec::new();
    for ac in slot.state.relaxation.node_lp.active_cuts_list() {
        let keep = !slot.cuts.local_cut_refs.contains(&ac.row_ref)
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
        if !cut_entry.validity().reach().holds_at(active_level)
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

    Ok(())
}

#[cfg(feature = "vipr")]
fn record_binary_branch_fragment(
    frag: &mut stitch::WorkerProofFragment,
    parent_id: store::NodeId,
    spawned: &[store::NodeRecord],
) -> Result<(), vipr::ViprError> {
    let (Some(c0), Some(c1)) = (spawned.first(), spawned.get(1)) else {
        return Err(vipr::ViprError::UnknownReference);
    };
    let Some(last_delta) = c0.payload.deltas.last() else {
        return Err(vipr::ViprError::UnknownReference);
    };
    let below = match last_delta.side {
        domain::Side::Upper => last_delta.value,
        domain::Side::Lower => last_delta
            .value
            .checked_sub(1)
            .ok_or(vipr::ViprError::CapacityOverflow)?,
    };
    let (down_id, up_id) = match last_delta.side {
        domain::Side::Upper => (c0.id, c1.id),
        domain::Side::Lower => (c1.id, c0.id),
    };
    let _ = frag.record_branch(parent_id, last_delta.column, below, down_id, up_id)?;

    Ok(())
}

#[cfg(feature = "vipr")]
struct SpawnViprTarget<'a> {
    spawned: &'a [store::NodeRecord],
    pruned_cand: Option<branch::BranchCandidate>,
    allocator: &'a mut store::WorkerNodeAllocator,
}

#[cfg(feature = "vipr")]
fn record_spawn_fragment(
    frag: &mut stitch::WorkerProofFragment,
    ctx: &state::LevelContext,
    snap: &stitch::ViprEpochSnapshot,
    parent_bounds: &stitch::FragmentActiveBounds,
    parent_id: store::NodeId,
    target: SpawnViprTarget<'_>,
) -> Result<(), vipr::ViprError> {
    let SpawnViprTarget {
        spawned,
        pruned_cand,
        allocator,
    } = target;
    if spawned.len() == 2 {
        return record_binary_branch_fragment(frag, parent_id, spawned);
    }
    if spawned.len() == 1
        && let Some(c0) = spawned.first()
        && let Some(last_delta) = c0.payload.deltas.last()
    {
        let closed_id = allocator.next_id();
        let below = match last_delta.side {
            domain::Side::Upper => last_delta.value,
            domain::Side::Lower => last_delta
                .value
                .checked_sub(1)
                .ok_or(vipr::ViprError::CapacityOverflow)?,
        };
        let (down_id, up_id) = match last_delta.side {
            domain::Side::Upper => (c0.id, closed_id),
            domain::Side::Lower => (closed_id, c0.id),
        };
        let (down_bounds, up_bounds) = frag.record_branch_with_bounds(
            parent_id,
            last_delta.column,
            below,
            down_id,
            up_id,
            parent_bounds,
        )?;
        let closed_bounds = if closed_id == down_id {
            &down_bounds
        } else {
            &up_bounds
        };
        let _ = leaf::derive_exact_leaf_into_fragment(
            frag,
            &ctx.problems.problem,
            ctx.objective.active_level,
            snap,
            closed_bounds,
            closed_id,
            vipr::CutoffUsage::Allowed,
        )?;
        return Ok(());
    }
    if spawned.is_empty()
        && let Some(cand) = pruned_cand
    {
        let down_id = allocator.next_id();
        let up_id = allocator.next_id();
        let (down_bounds, up_bounds) = frag.record_branch_with_bounds(
            parent_id,
            cand.column,
            cand.below,
            down_id,
            up_id,
            parent_bounds,
        )?;
        let _ = leaf::derive_exact_leaf_into_fragment(
            frag,
            &ctx.problems.problem,
            ctx.objective.active_level,
            snap,
            &down_bounds,
            down_id,
            vipr::CutoffUsage::Allowed,
        )?;
        let _ = leaf::derive_exact_leaf_into_fragment(
            frag,
            &ctx.problems.problem,
            ctx.objective.active_level,
            snap,
            &up_bounds,
            up_id,
            vipr::CutoffUsage::Allowed,
        )?;
        return Ok(());
    }

    let _ = leaf::derive_exact_leaf_into_fragment(
        frag,
        &ctx.problems.problem,
        ctx.objective.active_level,
        snap,
        parent_bounds,
        parent_id,
        vipr::CutoffUsage::Allowed,
    )?;

    Ok(())
}
