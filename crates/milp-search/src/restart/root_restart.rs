//! Restarted root-stage orchestration, symmetry re-detection, clean-frontier restarts, and
//! [`state::LevelContext`] construction.

use std::sync::Arc;

use milp_core::{clock, invariant, problem, proof};
use milp_cuts::pool;
use milp_exact::number;
use milp_model::kernel::{cert_policy, metrics, model, structure, trail as kernel_trail};
use milp_model::lp_bridge::basis;
use milp_model::policy;
use milp_presolve::postsolve;

use super::carry;
use super::execute;
use super::finalize;
use crate as search;
use crate::branch::{reduced_costs, state, store, trail};
use crate::{barrier, commit, coordinator, cut_carry, root, warm};

/// Outcome of [`apply_clean_frontier_restart`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CleanFrontierOutcome {
    /// Neither active global fixings nor learned restart state were present.
    Skipped,
    /// Open frontier was rebuilt around the accumulated global fixings.
    Applied,
    /// Conflicting cutoff-valid fixings closed the tree with an optimal incumbent.
    Closed,
    /// Conflicting fixings proved infeasibility with no incumbent.
    Infeasible,
}

/// Outcome of [`apply_root_restart`].
pub(crate) enum RootRestartOutcome {
    /// No committed fixing mapped to the original space; nothing changed.
    Skipped,
    /// The fixed formulation is infeasible and no incumbent exists.
    Infeasible,
    /// The fixed formulation is infeasible, so the incumbent is optimal and the frontier closed.
    Closed,
    /// The restarted root proved unboundedness, carrying the candidate ray if available.
    Unbounded { ray: Option<proof::Ray> },
    /// The tree continues on the restarted formulation from its re-solved root.
    Restarted(Box<RestartedRoot>),
    /// Budget or cancellation stopped the restarted root stage.
    Stopped {
        /// Authoritative stop reason returned by the root stage.
        reason: clock::StopReason,
        /// Resumable stage state when running under a resumable slice schedule.
        suspended: Option<SuspendedRestartRoot>,
        /// Symmetry detection status reached prior to stopping.
        symmetry_status: super::SymmetryDetectionStatus,
    },
}

/// A restarted root stage stopped by a slice budget, with the root LP work it measured.
pub(crate) struct SuspendedRestartRoot {
    pub(super) stage: Box<root::SuspendedRootStage>,
    pub(super) root_lp_sub_ticks: u64,
    pub(crate) symmetry_status: super::SymmetryDetectionStatus,
    pub(super) pre_restart_symmetry: super::PreRestartSymmetry,
    /// Starting basis for a root LP that the stop came before.
    pub(super) warm_basis: Option<postsolve::ProblemBasis>,
    /// Generation below which the cut pool holds cuts carried from the previous formulation.
    pub(super) carried_below: u64,
}

/// Previous root basis and cut schedule that [`apply_root_restart`] launches with.
pub(crate) struct RestartLaunch<'a> {
    pub(crate) root_basis: Option<&'a basis::BasisState>,
    pub(crate) cut_schedule: root::RootCutSchedule,
}

/// Root state of the restarted formulation that the tree loop adopts.
pub(crate) struct RestartedRoot {
    pub(crate) root_basis: Option<basis::BasisState>,
    pub(crate) root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
    pub(crate) symmetry_status: super::SymmetryDetectionStatus,
}

pub(super) fn detect_restarted_symmetry_if_due(
    ctx_arc: &mut Arc<state::LevelContext>,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    global_clock: &mut clock::GlobalClock,
    global_metrics: &mut metrics::Metrics,
    pre_restart_symmetry: super::PreRestartSymmetry,
) -> Result<super::SymmetryDetectionStatus, search::SearchError> {
    let cert_pol = cert_policy::CertificationPolicy::from_policy(mip_policy.cert);
    if !cert_pol.permits_symmetry(mip_policy.symmetry.enabled) {
        return Ok(super::SymmetryDetectionStatus::Checked);
    }
    if mip_policy.symmetry.trigger != policy::SymmetryTrigger::Root
        && pre_restart_symmetry == super::PreRestartSymmetry::Absent
    {
        return Ok(super::SymmetryDetectionStatus::Pending);
    }
    if !matches!(
        search::check_budget(mip_policy, global_clock, cancel),
        clock::CheckOutcome::Continue
    ) {
        return Ok(super::SymmetryDetectionStatus::Pending);
    }
    let mut sym_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let rem_sym = search::remaining_work_sub_ticks(mip_policy, global_clock);
    let sym_det = coordinator::records::run_bounded_symmetry(
        &ctx_arc.problems.problem,
        mip_policy,
        rem_sym,
        cancel,
        &mut sym_clk,
    )?;
    let sd = sym_clk.take_delta();
    global_metrics.record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
    global_clock.merge_deltas([sd]);
    if !sym_det.propagator.is_empty() {
        Arc::make_mut(ctx_arc).symmetry = Some(Arc::new(sym_det.propagator));
    }

    Ok(super::SymmetryDetectionStatus::Checked)
}

/// Re-presolves the original problem under the committed global fixings and re-runs the root
/// stage on it, so the tree resumes from a cut root relaxation rather than a bare node.
///
/// Global cuts carry over when [`carry::RestartMap`] proves them valid on the new formulation.
/// Clauses are dropped. Pseudocosts only steer, so they carry over on every column both
/// formulations keep unmerged.
pub(crate) fn apply_root_restart(
    coord: &mut commit::CoordinatorState,
    ctx_arc: &mut Arc<state::LevelContext>,
    barrier_runner: &mut barrier::BarrierRunner,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    hooks: coordinator::SearchAccounting<'_>,
    launch: RestartLaunch<'_>,
) -> Result<RootRestartOutcome, search::SearchError> {
    let pre_restart_symmetry = if ctx_arc.symmetry.is_some() {
        super::PreRestartSymmetry::Present
    } else {
        super::PreRestartSymmetry::Absent
    };
    let mut new_ctx = match execute::execute_restart(
        coord,
        ctx_arc,
        mip_policy,
        hooks.heur_scheduler.ablation_overrides(),
        cancel,
        hooks.global_clock,
        hooks.global_metrics,
    )? {
        execute::ExecuteRestartOutcome::Infeasible => {
            return Ok(close_under_cutoff(coord, mip_policy));
        }
        execute::ExecuteRestartOutcome::Skipped => return Ok(RootRestartOutcome::Skipped),
        execute::ExecuteRestartOutcome::Restarted { ctx, orig_fixings } => {
            coord.fixings.orig_fixings = orig_fixings;
            ctx
        }
    };
    let sym_status = detect_restarted_symmetry_if_due(
        &mut new_ctx,
        mip_policy,
        cancel,
        hooks.global_clock,
        hooks.global_metrics,
        pre_restart_symmetry,
    )?;
    let col_map = |old_col| restarted_column(ctx_arc, &new_ctx, old_col);
    coord.tables.pseudocosts.table = Arc::new(coord.tables.pseudocosts.table.remapped(col_map));
    coord.tables.pseudocosts.rev = coord.tables.pseudocosts.rev.saturating_add(1);
    coord.tables.pending_pseudocosts = std::mem::take(&mut coord.tables.pending_pseudocosts)
        .remap_columns(col_map)
        .unwrap_or_default();
    let mut clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let warm_basis = match launch.root_basis.zip(barrier_runner.lowered()) {
        Some((state, lowered)) => {
            warm::across_restart(state, &lowered, ctx_arc, &new_ctx, &mut clk)
                .map_err(|detail| search::SearchError::Invariant { detail })?
        }
        None => None,
    };
    let (carried_cuts, carried_below) = carry::across(
        &coord.tables.cuts.table,
        ctx_arc,
        &new_ctx,
        mip_policy,
        &mut clk,
    );
    hooks
        .global_metrics
        .record_phase(metrics::Phase::RestartLexHandoff, clk.spent_sub_ticks());
    hooks.global_clock.absorb(&mut clk);
    *ctx_arc = new_ctx;

    coord.fixings.table = reduced_costs::GlobalFixingTable::new();
    coord.fixings.rev = coord.fixings.rev.saturating_add(1);
    coord.tables.pseudocosts.last_writer = None;
    coord.tables.cuts.rev = coord.tables.cuts.rev.saturating_add(1);
    coord.tables.cuts.last_writer = None;
    coord
        .tables
        .replace_clauses(milp_model::kernel::conflict::ConflictStore::from_policy(
            &mip_policy.kernel,
        ));
    coord.tree.open.clear_paused();
    coord.snapshots.last_primals = None;
    coord.snapshots.last_frac_snapshot = None;
    coord.snapshots.last_frac_snapshot_rev = 0;
    coord.snapshots.last_rens_frac_snapshot_rev = 0;
    coord.restart.fixings_at_restart = 0;
    coord.tables.cuts.table = Arc::new(carried_cuts);

    run_restarted_root(
        coord,
        ctx_arc,
        barrier_runner,
        mip_policy,
        cancel,
        hooks,
        super::RestartRootResume::Fresh {
            cut_schedule: launch.cut_schedule,
            symmetry_status: sym_status,
            pre_restart_symmetry,
            warm_basis,
            carried_below,
        },
    )
}

/// Runs, or resumes from a suspended stage in `resume`, the root stage of a restarted formulation
/// and adopts its outcome: the frontier, worker slots, cut pool, incumbent and dual bound.
pub(crate) fn run_restarted_root(
    coord: &mut commit::CoordinatorState,
    ctx_arc: &mut Arc<state::LevelContext>,
    barrier_runner: &mut barrier::BarrierRunner,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    hooks: coordinator::SearchAccounting<'_>,
    resume: super::RestartRootResume,
) -> Result<RootRestartOutcome, search::SearchError> {
    let (
        stage,
        cut_schedule,
        prior_root_lp_sub_ticks,
        mut sym_status,
        pre_restart_symmetry,
        warm_basis,
        carried_below,
    ) = match resume {
        super::RestartRootResume::Suspended {
            pending,
            cut_schedule,
        } => (
            Some(pending.stage),
            cut_schedule,
            pending.root_lp_sub_ticks,
            pending.symmetry_status,
            pending.pre_restart_symmetry,
            pending.warm_basis,
            pending.carried_below,
        ),
        super::RestartRootResume::Fresh {
            cut_schedule,
            symmetry_status,
            pre_restart_symmetry,
            warm_basis,
            carried_below,
        } => (
            None,
            cut_schedule,
            0,
            symmetry_status,
            pre_restart_symmetry,
            warm_basis,
            carried_below,
        ),
    };
    if sym_status == super::SymmetryDetectionStatus::Pending {
        sym_status = detect_restarted_symmetry_if_due(
            ctx_arc,
            mip_policy,
            cancel,
            hooks.global_clock,
            hooks.global_metrics,
            pre_restart_symmetry,
        )?;
    }
    let epoch_gen =
        u32::try_from(coord.restart.generation).map_err(|_| search::SearchError::Invariant {
            detail: invariant::Error::new(&"restart::root_restart::epoch_gen_overflow"),
        })?;
    let mut cut_pool = std::mem::replace(
        &mut coord.tables.cuts.table,
        Arc::new(pool::CutPool::with_capacity(0)),
    );
    let mut root_metrics = metrics::Metrics::new();
    let clock_before = hooks.global_clock.cumulative_sub_ticks();
    let execution = barrier_runner.execution().clone();
    let held_limits = coord.primal_dual.held_limits.clone();
    let held_level_ids = coord.primal_dual.held_level_ids.clone();
    let root_out = root::run_root_stage(
        root::RootStageRequest {
            ctx: ctx_arc,
            mip_policy,
            execution: &execution,
            carried_incumbent: coord.primal_dual.incumbent.clone(),
            exact_held: &held_limits,
            held_levels: proof::HeldLevels::Only(&held_level_ids),
            cancel,
            state: root::types::RootStageResume {
                warm_basis: warm_basis.as_ref().map(warm::WarmBasis::Carried),
                resume: stage,
                prior_root_lp_sub_ticks,
                prior_lp_cost: hooks.global_metrics.lp_cost(),
            },
            schedule: root::types::RootStageSchedule {
                cut_schedule,
                pre_lp_cap: mip_policy.search.budgets.root_stage_cap,
            },
        },
        root::RootStageTargets {
            cut_pool: Arc::make_mut(&mut cut_pool),
            fixings: &mut coord.fixings.table,
            global_clock: hooks.global_clock,
            global_metrics: &mut root_metrics,
            heur_scheduler: hooks.heur_scheduler,
            heur_delta: hooks.heur_delta,
            observer: hooks.observer,
        },
    )?;
    let root_lp_sub_ticks = prior_root_lp_sub_ticks
        .saturating_add(root_metrics.phase_sub_ticks(metrics::Phase::RootLp));
    if matches!(root_out, root::RootStageOutcome::ReadyForTree(_)) && carried_below > 0 {
        let mut clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        cut_carry::retire_unused(Arc::make_mut(&mut cut_pool), carried_below, &mut clk);
        hooks.global_clock.absorb(&mut clk);
    }
    // Root-stage setup no phase window covers (lowering, propagation setup) is restart overhead.
    let unattributed = hooks
        .global_clock
        .cumulative_sub_ticks()
        .saturating_sub(clock_before)
        .saturating_sub(root_metrics.total_phase_sub_ticks());
    root_metrics.record_phase(metrics::Phase::RestartLexHandoff, unattributed);
    coordinator::metrics_merge::merge_into_metrics(hooks.global_metrics, &root_metrics);
    coord.tables.cuts.table = cut_pool;
    coord.fixings.rev = coord.fixings.rev.saturating_add(1);
    coord.tables.cuts.rev = coord.tables.cuts.rev.saturating_add(1);
    coord.tables.cuts.last_writer = None;

    let (incumbents, root_dual, next) = match root_out {
        root::RootStageOutcome::Infeasible => {
            // The formulation changed, so the tree still adopts the (empty) restarted root.
            return Ok(match close_under_cutoff(coord, mip_policy) {
                RootRestartOutcome::Closed => {
                    barrier_runner.rebuild_slots(ctx_arc, mip_policy, epoch_gen)?;
                    barrier_runner.sync_symmetry(ctx_arc.symmetry.as_ref());
                    RootRestartOutcome::Restarted(Box::new(RestartedRoot {
                        root_basis: None,
                        root_reduced_costs: None,
                        symmetry_status: sym_status,
                    }))
                }
                other => other,
            });
        }
        root::RootStageOutcome::Optimal {
            incumbent,
            dual_bound,
            root_reduced_costs,
        } => {
            coord
                .tree
                .open
                .restart_with(store::FrontierQueue::new(mip_policy.branch.node_selection));
            barrier_runner.rebuild_slots(ctx_arc, mip_policy, epoch_gen)?;
            barrier_runner.sync_symmetry(ctx_arc.symmetry.as_ref());
            (
                vec![incumbent],
                Some(dual_bound),
                RootRestartOutcome::Restarted(Box::new(RestartedRoot {
                    root_basis: None,
                    root_reduced_costs,
                    symmetry_status: sym_status,
                })),
            )
        }
        root::RootStageOutcome::Unbounded { ray, incumbent } => {
            coord
                .tree
                .open
                .restart_with(store::FrontierQueue::new(mip_policy.branch.node_selection));
            coord.primal_dual.candidate_ray =
                ray.or_else(|| coord.primal_dual.candidate_ray.take());
            coord.primal_dual.best_dual_bound = None;
            barrier_runner.rebuild_slots(ctx_arc, mip_policy, epoch_gen)?;
            barrier_runner.sync_symmetry(ctx_arc.symmetry.as_ref());
            (
                incumbent.into_iter().collect(),
                None,
                RootRestartOutcome::Unbounded {
                    ray: coord.primal_dual.candidate_ray.clone(),
                },
            )
        }
        root::RootStageOutcome::Stopped {
            reason,
            best_dual_bound,
            incumbent,
            suspended,
            ..
        } => {
            reset_bare_root(coord, best_dual_bound.clone(), mip_policy);
            barrier_runner.rebuild_slots(ctx_arc, mip_policy, epoch_gen)?;
            barrier_runner.sync_symmetry(ctx_arc.symmetry.as_ref());
            let next = RootRestartOutcome::Stopped {
                reason,
                suspended: suspended
                    .filter(|_| cut_schedule == root::RootCutSchedule::RunInStage3Resumable)
                    .map(|stage| SuspendedRestartRoot {
                        stage,
                        root_lp_sub_ticks,
                        symmetry_status: sym_status,
                        pre_restart_symmetry,
                        warm_basis,
                        carried_below,
                    }),
                symmetry_status: sym_status,
            };
            (incumbent.into_iter().collect(), best_dual_bound, next)
        }
        root::RootStageOutcome::ReadyForTree(ready) => {
            let ready = *ready;
            let frontier = finalize::remap_restarted_frontier(
                ready.frontier,
                &mut coord.tree.node_allocator,
                coord.restart.generation,
                mip_policy.branch.node_selection,
            );
            coord.tree.open.restart_with(frontier);
            barrier_runner.reseed_from_root(
                ctx_arc,
                barrier::RootSeed {
                    lowered: ready.model.lowered,
                    root_basis: ready.model.root_basis.clone(),
                    worker0_lp: ready.handoff.initial_worker0_lp,
                    completion: ready.completion,
                    zero_root_flags: ready.handoff.zero_root_flags,
                },
                mip_policy,
                epoch_gen,
            )?;
            barrier_runner.sync_symmetry(ctx_arc.symmetry.as_ref());
            coord.snapshots.last_primals = ready.model.root_primals.map(Arc::new);
            let mut incumbents = ready.bounds.verified_incumbents;
            incumbents.extend(ready.bounds.incumbent);
            (
                incumbents,
                ready.bounds.best_dual_bound,
                RootRestartOutcome::Restarted(Box::new(RestartedRoot {
                    root_basis: ready.model.root_basis,
                    root_reduced_costs: ready.model.root_reduced_costs,
                    symmetry_status: sym_status,
                })),
            )
        }
    };

    if let Some(d) = root_dual
        && coord
            .primal_dual
            .best_dual_bound
            .as_ref()
            .is_none_or(|cur| d > *cur)
    {
        coord.primal_dual.best_dual_bound = Some(d);
    }
    let mut merged = coord.primal_dual.incumbent.take();
    for inc in incumbents {
        merged = commit::merge_inc(merged, Some(inc));
    }
    coord.primal_dual.incumbent = merged;
    coord
        .tree
        .open
        .sync_selection_context(store::SelectionContext {
            incumbent_obj: coord
                .primal_dual
                .incumbent
                .as_ref()
                .map(|i| i.point.objective.to_f64_lossy()),
            best_dual_bound: coord
                .primal_dual
                .best_dual_bound
                .as_ref()
                .map(number::Rational::to_f64_lossy),
            nodes_processed: hooks.global_metrics.nodes_processed(),
            dual_stall_epochs: 0,
        });
    coord.primal_dual.incumbent_kernel_pool.clear();
    if let Some(crushed) = coord
        .primal_dual
        .incumbent
        .as_ref()
        .and_then(|inc| commit::crush_incumbent_for_pool(ctx_arc, inc))
    {
        let _ = commit::push_incumbent_kernel_pool(
            &mut coord.primal_dual.incumbent_kernel_pool,
            crushed,
        );
    }
    coord.primal_dual.incumbent_rev = coord.primal_dual.incumbent_rev.saturating_add(1);

    Ok(next)
}

/// Settles a fixed formulation proven infeasible: the fixings only exclude solutions no better
/// than the incumbent, so an incumbent is optimal; without one the level is infeasible.
fn close_under_cutoff(
    coord: &mut commit::CoordinatorState,
    mip_policy: &policy::MipPolicy,
) -> RootRestartOutcome {
    let Some(inc) = coord.primal_dual.incumbent.as_ref() else {
        return RootRestartOutcome::Infeasible;
    };
    if !coord.has_unproved_leaf_closure()
        && coord
            .primal_dual
            .best_dual_bound
            .as_ref()
            .is_none_or(|cur| inc.point.objective > *cur)
    {
        coord.primal_dual.best_dual_bound = Some(inc.point.objective.clone());
    }
    coord
        .tree
        .open
        .restart_with(store::FrontierQueue::new(mip_policy.branch.node_selection));
    RootRestartOutcome::Closed
}

/// Replaces the frontier with one bare root node carrying `bound` (or the global bound).
fn reset_bare_root(
    coord: &mut commit::CoordinatorState,
    bound: Option<number::Rational>,
    mip_policy: &policy::MipPolicy,
) {
    let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
    let mut r_node = store::StoredNode::root(
        coord.tree.node_allocator.next_id(),
        coord.restart.generation,
    );
    r_node.bound.lower = match (bound, coord.primal_dual.best_dual_bound.clone()) {
        (Some(b), Some(cur)) => Some(if b > cur { b } else { cur }),
        (b, cur) => b.or(cur),
    };
    frontier.push(r_node);
    coord.tree.open.restart_with(frontier);
}

/// Maps a column of the pre-restart reduced space onto the restarted one when both keep it as
/// the same unmerged original column.
pub(super) fn restarted_column(
    old: &state::LevelContext,
    new: &state::LevelContext,
    old_col: problem::column::Id,
) -> Option<problem::column::Id> {
    let orig = old.problems.postsolve.unmerged_original_column(old_col)?;
    let new_ps = &new.problems.postsolve;
    let new_col = match new_ps.column_fates() {
        None => orig,
        Some(fates) => match fates.get(orig.slot())? {
            postsolve::Fate::Kept(col) => *col,
            _ => return None,
        },
    };
    (new_ps.unmerged_original_column(new_col) == Some(orig)).then_some(new_col)
}

/// Applies a clean-frontier mid-tree restart: preserves cuts, clauses, pseudocosts, global
/// fixings, incumbent pool, and worker LP bases while rebuilding only the open frontier around a
/// root node carrying accumulated active global fixings.
pub(crate) fn apply_clean_frontier_restart(
    coord: &mut commit::CoordinatorState,
    ctx: &state::LevelContext,
    root_basis: Option<&basis::BasisState>,
    mip_policy: &policy::MipPolicy,
    global_metrics: &mut metrics::Metrics,
) -> Result<CleanFrontierOutcome, search::SearchError> {
    let active_fixings = coord.active_global_fixings_slice(ctx.objective.active_level);
    if active_fixings.is_empty() && !super::has_learned_restart_state(coord) {
        return Ok(CleanFrontierOutcome::Skipped);
    }

    let mut boxes: Vec<kernel_trail::ColBox> = ctx
        .problems
        .kernel_model
        .columns()
        .iter()
        .map(|spec| kernel_trail::ColBox::from_spec(*spec))
        .collect();
    let mut deltas = Vec::with_capacity(active_fixings.len());
    for fix in active_fixings.iter() {
        if let Some(cbox) = boxes.get_mut(fix.column.slot()) {
            match cbox.tighten(fix.side, fix.value) {
                kernel_trail::TightenBoxOutcome::Tightened { next, .. } => {
                    *cbox = next;
                }
                kernel_trail::TightenBoxOutcome::Conflict => {
                    return Ok(match close_under_cutoff(coord, mip_policy) {
                        RootRestartOutcome::Closed => CleanFrontierOutcome::Closed,
                        _ => CleanFrontierOutcome::Infeasible,
                    });
                }
                kernel_trail::TightenBoxOutcome::Unchanged => {}
            }
        }
        deltas.push(
            trail::PendingBoundDelta::new(fix.column, fix.side, fix.value, trail::BoxOrigin::Exact)
                .with_depth(0),
        );
    }

    execute::record_restart_bookkeeping(coord, global_metrics)?;
    coord.restart.fixings_at_restart = active_fixings.len();

    let mut restarted_frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
    restarted_frontier.sync_selection_context(store::SelectionContext {
        incumbent_obj: coord
            .primal_dual
            .incumbent
            .as_ref()
            .map(|i| i.point.objective.to_f64_lossy()),
        best_dual_bound: coord
            .primal_dual
            .best_dual_bound
            .as_ref()
            .map(number::Rational::to_f64_lossy),
        nodes_processed: global_metrics.nodes_processed(),
        dual_stall_epochs: 0,
    });
    let mut r_node = store::StoredNode::root(
        coord.tree.node_allocator.next_id(),
        coord.restart.generation,
    );
    r_node.bound.lower = coord.primal_dual.best_dual_bound.clone();
    r_node.payload.deltas = deltas;
    r_node.payload.basis = root_basis.cloned();
    restarted_frontier.push(r_node);

    coord.tree.open.restart_with(restarted_frontier);
    coord.snapshots.last_frac_snapshot = None;
    coord.snapshots.last_rens_frac_snapshot_rev = coord.snapshots.last_frac_snapshot_rev;

    Ok(CleanFrontierOutcome::Applied)
}

/// Builds a [`state::LevelContext`] from reduced problem, postsolve, and structure tables.
pub(crate) fn build_level_ctx(
    problem_arc: Arc<problem::Problem>,
    orig_arc: Arc<problem::Problem>,
    ps: postsolve::Postsolve,
    st: structure::Structure,
    active_slot: usize,
) -> Result<state::LevelContext, search::SearchError> {
    let km = Arc::new(model::Model::from_problem(&problem_arc)?);
    let bundle = state::ProblemBundle::new(problem_arc, orig_arc, km, Arc::new(st), Arc::new(ps));

    Ok(state::LevelContext::new(bundle, active_slot, None)?)
}
