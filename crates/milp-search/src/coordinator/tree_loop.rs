//! Main epoch-based tree search loop, restart dispatch, and level completion handling.

use std::sync::Arc;

use milp_core::{clock, problem, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{cert_policy, conflict, memory, metrics};
use milp_model::policy;

use super::metrics_merge;
use super::records;
use super::root_helpers;
use super::slice_policy;
use crate::branch::store;
#[cfg(feature = "vipr")]
use crate::vipr_bridge;
use crate::{self as search, barrier, commit, epoch, restart};

pub(super) struct TreeResumeEnv<'a> {
    #[cfg(feature = "vipr")]
    pub(super) prob: &'a problem::Problem,
    pub(super) active_level: problem::objective::LevelId,
    pub(super) mode: super::SolvePhaseMode,
    pub(super) table_retention: restart::finalize::TableRetention,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) cancel: Option<&'a clock::CancelToken>,
    #[cfg(not(feature = "vipr"))]
    pub(super) cert_pol: cert_policy::CertificationPolicy,
}

pub(super) fn resume_tree_search(
    tree_state: super::ResumableTreeState,
    env: TreeResumeEnv<'_>,
    global_clock: clock::GlobalClock,
    global_metrics: metrics::Metrics,
    heur_scheduler: heur::scheduler::HeurScheduler,
    heur_delta: heur::scheduler::SchedulerDelta,
    observer: &mut dyn search::SearchObserver,
) -> Result<super::ControlledSliceResult, search::SearchError> {
    run_tree_search_loop(
        tree_state,
        slice_policy::RestartStep::Continue,
        env,
        global_clock,
        global_metrics,
        (heur_scheduler, heur_delta),
        observer,
    )
}

pub(super) fn run_tree_search_loop(
    mut tree: super::ResumableTreeState,
    initial_restart: slice_policy::RestartStep,
    env: TreeResumeEnv<'_>,
    mut global_clock: clock::GlobalClock,
    mut global_metrics: metrics::Metrics,
    heur: (
        heur::scheduler::HeurScheduler,
        heur::scheduler::SchedulerDelta,
    ),
    observer: &mut dyn search::SearchObserver,
) -> Result<super::ControlledSliceResult, search::SearchError> {
    let (mut heur_scheduler, mut heur_delta) = heur;
    let mip_policy = env.mip_policy;
    let cancel = env.cancel;
    let active_level = env.active_level;
    #[cfg(feature = "vipr")]
    let cert_pol = cert_policy::CertificationPolicy::from_policy(mip_policy.cert);
    #[cfg(not(feature = "vipr"))]
    let cert_pol = env.cert_pol;

    observer.on_event(&search::SearchEvent::StageEntered {
        stage: search::DriverStage::EpochTreeSearch,
        level: active_level,
    });

    let lazy_has_frac = tree
        .ctx_arc
        .problems
        .original_problem
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);

    let mut exit: Option<restart::finalize::TreeExit> = match initial_restart {
        slice_policy::RestartStep::Continue => None,
        slice_policy::RestartStep::Infeasible => Some(restart::finalize::TreeExit::Infeasible),
        slice_policy::RestartStep::Unbounded => Some(restart::finalize::TreeExit::Unbounded),
    };

    loop {
        if exit.is_some() {
            break;
        }
        if tree.coord.tree.frontier.is_empty() && tree.coord.tree.paused_tasks.is_empty() {
            break;
        }
        if let (Some(lb), Some(inc)) = (
            &tree.coord.primal_dual.best_dual_bound,
            &tree.coord.primal_dual.incumbent,
        ) && *lb >= inc.point.objective
            && !lazy_has_frac
        {
            break;
        }
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, &global_clock, cancel)
        {
            exit = Some(restart::finalize::TreeExit::Stopped(reason));
            break;
        }
        if let Some(pending) = tree.restart.pending_root.take() {
            exit = root_helpers::run_root_restart(
                &mut tree,
                Some(pending),
                &env,
                super::SearchAccounting {
                    global_clock: &mut global_clock,
                    global_metrics: &mut global_metrics,
                    heur_scheduler: &mut heur_scheduler,
                    heur_delta: &mut heur_delta,
                    observer,
                },
            )?
            .into_exit();
            if exit.is_some() {
                break;
            }
            continue;
        }
        let est_mem = memory::logical_bytes_for_count(tree.coord.tree.frontier.len(), 2_048);
        if est_mem >= mip_policy.search.epoch.tree_memory_limit.get() {
            exit = Some(restart::finalize::TreeExit::Stopped(
                clock::StopReason::MemoryLimit,
            ));
            break;
        }

        let mut combined_metrics = tree.prior.metrics.clone();
        metrics_merge::merge_into_metrics(&mut combined_metrics, &global_metrics);

        if let Some(node_cap) = mip_policy.search.budgets.node_limit
            && combined_metrics.nodes_processed() >= node_cap.get()
        {
            exit = Some(restart::finalize::TreeExit::Stopped(
                clock::StopReason::WorkLimit,
            ));
            break;
        }
        if let Some(sol_cap) = mip_policy.search.budgets.solution_limit
            && tree.coord.primal_dual.solutions_found >= sol_cap.get()
        {
            exit = Some(restart::finalize::TreeExit::Stopped(
                clock::StopReason::WorkLimit,
            ));
            break;
        }

        let should_run_sym = if cert_pol.permits_symmetry(mip_policy.symmetry.enabled) {
            match mip_policy.symmetry.trigger {
                policy::SymmetryTrigger::Root => false,
                policy::SymmetryTrigger::FirstBranch => !tree.symmetry.first_branch_done,
                policy::SymmetryTrigger::Periodic => {
                    !tree.symmetry.first_branch_done
                        || combined_metrics.nodes_processed() >= tree.symmetry.next_periodic_nodes
                }
                _ => false,
            }
        } else {
            false
        };
        if should_run_sym {
            tree.symmetry.first_branch_done = true;
            if mip_policy.symmetry.trigger == policy::SymmetryTrigger::Periodic {
                tree.symmetry.next_periodic_nodes = combined_metrics
                    .nodes_processed()
                    .saturating_add(u64::from(mip_policy.symmetry.detection_nodes.get()));
            }
            let mut sym_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
            let rem_sym = search::remaining_work_sub_ticks(mip_policy, &global_clock);
            let sym_det = records::run_bounded_symmetry(
                &tree.ctx_arc.problems.problem,
                mip_policy,
                rem_sym,
                cancel,
                &mut sym_clk,
            )?;
            if !sym_det.propagator.is_empty() {
                let mut cloned_ctx = (*tree.ctx_arc).clone();
                cloned_ctx.symmetry = Some(Arc::new(sym_det.propagator));
                tree.ctx_arc = Arc::new(cloned_ctx);
                tree.barrier_runner
                    .sync_symmetry(tree.ctx_arc.symmetry.as_ref());
                if tree.symmetry.lex_cuts == super::StaticLexEmission::Pending {
                    root_helpers::emit_static_lex_cuts_into_coord(
                        &mut tree.coord,
                        &tree.ctx_arc,
                        mip_policy,
                        &mut sym_clk,
                    );
                    tree.symmetry.lex_cuts = super::StaticLexEmission::Emitted;
                }
            }
            let sd = sym_clk.take_delta();
            global_metrics.record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
            combined_metrics.record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
            global_clock.merge_deltas([sd]);
            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, &global_clock, cancel)
            {
                exit = Some(restart::finalize::TreeExit::Stopped(reason));
                break;
            }
        }

        let paused_progress_before = (!tree.coord.tree.paused_tasks.is_empty()).then(|| {
            tree.coord
                .tree
                .paused_tasks
                .iter()
                .map(|p| {
                    (
                        p.node.id,
                        p.node.payload.deltas.len(),
                        p.node.bound.lower.clone(),
                        p.node
                            .payload
                            .basis
                            .as_ref()
                            .map(|b| Arc::clone(&b.snapshot)),
                        p.node
                            .payload
                            .completion_basis
                            .as_ref()
                            .map(|b| Arc::clone(&b.snapshot)),
                    )
                })
                .collect::<Vec<_>>()
        });
        let frontier_len_before_epoch = tree.coord.tree.frontier.len();
        let nodes_before_epoch = global_metrics.nodes_processed();
        let pivots_before_epoch = global_metrics.simplex_pivots();
        let inc_rev_before_epoch = tree.coord.primal_dual.incumbent_rev;
        let fix_rev_before_epoch = tree.coord.fixings.rev;
        let pool_rev_before_epoch = tree.coord.tables.cuts.rev;

        let barrier_regime = epoch::epoch_regime(&tree.coord, &combined_metrics, &heur_scheduler);
        heur_scheduler.refresh_credits(
            &combined_metrics,
            &barrier_regime,
            &mip_policy.heur,
            tree.root.sub_mip_sub_ticks,
            tree.coord.primal_dual.incumbent_kernel_pool.len(),
            tree.barrier_runner.num_workers(),
        );
        tree.coord.tree.frontier.sync_regime(barrier_regime);
        tree.barrier_runner.sync_regime(barrier_regime);
        tree.coord
            .tree
            .frontier
            .sync_selection_context(store::SelectionContext {
                incumbent_obj: tree
                    .coord
                    .primal_dual
                    .incumbent
                    .as_ref()
                    .map(|inc| inc.point.objective.to_f64_lossy()),
                best_dual_bound: tree
                    .coord
                    .primal_dual
                    .best_dual_bound
                    .as_ref()
                    .map(number::Rational::to_f64_lossy),
                nodes_processed: combined_metrics.nodes_processed(),
                dual_stall_epochs: tree.restart.monitor.dual_stall_epochs(),
            });

        let tree_family_tracker = tree.barrier_runner.tree_family_tracker();
        let plan = epoch::plan_epoch_with_tracker(
            epoch::EpochPlanInput {
                epoch_index: tree.coord.epoch_index,
                num_workers: tree.barrier_runner.num_workers(),
                frontier: &mut tree.coord.tree.frontier,
                paused_tasks: &mut tree.coord.tree.paused_tasks,
                bounds: epoch::EpochPlanBounds {
                    best_incumbent: tree.coord.primal_dual.incumbent.as_ref(),
                    best_dual_bound: tree.coord.primal_dual.best_dual_bound.as_ref(),
                    incumbent_pool_len: tree.coord.primal_dual.incumbent_kernel_pool.len(),
                },
                telemetry: epoch::EpochPlanTelemetry {
                    search_regime: barrier_regime,
                    search_metrics: &combined_metrics,
                    heur_scheduler: &heur_scheduler,
                    has_fresh_tree_frac_snapshot: tree.coord.snapshots.last_frac_snapshot_rev
                        > tree.coord.snapshots.last_rens_frac_snapshot_rev,
                },
                mip_policy,
                rule_costs: epoch::TreeRuleCosts::for_model(
                    &tree.ctx_arc.problems.kernel_model,
                    mip_policy.execution.family_weights(),
                ),
            },
            &tree_family_tracker,
        );
        if plan.assignments.is_empty() {
            break;
        }

        let view = tree
            .barrier_runner
            .build_epoch_view(barrier::EpochViewInput {
                coord: &tree.coord,
                ctx: &tree.ctx_arc,
                mip_policy,
                metrics: &combined_metrics,
                heur_scheduler: &heur_scheduler,
                search_regime: barrier_regime,
                global_clock: &global_clock,
                #[cfg(feature = "vipr")]
                plan: &plan,
                #[cfg(feature = "vipr")]
                vipr_rec: tree
                    .prior
                    .vipr_recorder
                    .as_ref()
                    .and_then(vipr_bridge::TreeViprState::as_active),
            })?;

        let results = tree.barrier_runner.run_epoch(&plan, &view, cancel)?;
        if results.is_empty() && clock::CancelToken::any_cancelled(cancel) {
            exit = Some(restart::finalize::TreeExit::Stopped(
                clock::StopReason::Cancelled,
            ));
            break;
        }

        let summary = commit::epoch::commit_barrier_epoch(
            &mut tree.coord,
            &tree.ctx_arc,
            mip_policy,
            results,
            commit::epoch::CommitTargets {
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_scheduler: &mut heur_scheduler,
                #[cfg(feature = "vipr")]
                vipr_rec: tree
                    .prior
                    .vipr_recorder
                    .as_mut()
                    .and_then(vipr_bridge::TreeViprState::as_active_mut),
                observer,
            },
        )?;
        #[cfg(feature = "vipr")]
        if summary.vipr_budget_capped {
            tree.prior.vipr_recorder = Some(vipr_bridge::TreeViprState::BudgetCapped);
        }
        heur_delta.merge(&summary.heur_delta);
        if summary.dual_bound_improved {
            heur_scheduler.notify_dual_bound_improved(&mip_policy.heur.submip);
            tree.barrier_runner
                .notify_dual_bound_improved(&mip_policy.heur.submip);
        }
        if summary.incumbent_improved {
            let _ = commit::verify::apply_incumbent_reduced_cost_fixings(
                &mut tree.coord,
                &tree.ctx_arc,
                mip_policy,
                tree.rc_handoff.root.as_ref(),
            );
            root_helpers::maybe_polish_deferred_root_dual_bound(
                &mut tree,
                mip_policy,
                cancel,
                &mut global_clock,
                &mut global_metrics,
            );
        }
        tree.barrier_runner.sync_steering(&mut tree.steering);

        let mut post_commit_metrics = tree.prior.metrics.clone();
        metrics_merge::merge_into_metrics(&mut post_commit_metrics, &global_metrics);
        let post_commit_regime =
            epoch::epoch_regime(&tree.coord, &post_commit_metrics, &heur_scheduler);
        let ref_work_sub = post_commit_metrics
            .phase_sub_ticks(metrics::Phase::RootLp)
            .max(
                post_commit_metrics
                    .lp_cost()
                    .effective_resolve_sub_ticks(tree.ctx_arc.problems.kernel_model.total_nnz())
                    .unwrap_or(0),
            )
            .max(mip_policy.search.epoch.epoch_work_budget.sub_ticks());
        tree.restart.monitor.sync_regime(post_commit_regime);
        tree.restart.monitor.record_epoch(
            post_commit_metrics.phase_sub_ticks(metrics::Phase::NodeLp),
            tree.coord.primal_dual.best_dual_bound.as_ref(),
            tree.coord.primal_dual.incumbent.as_ref(),
            restart::EpochProgress::from_summary(&summary),
            ref_work_sub,
        );
        tree.coord.tree.frontier.sync_regime(post_commit_regime);
        tree.barrier_runner.sync_regime(post_commit_regime);
        tree.coord
            .tree
            .frontier
            .sync_selection_context(store::SelectionContext {
                incumbent_obj: tree
                    .coord
                    .primal_dual
                    .incumbent
                    .as_ref()
                    .map(|inc| inc.point.objective.to_f64_lossy()),
                best_dual_bound: tree
                    .coord
                    .primal_dual
                    .best_dual_bound
                    .as_ref()
                    .map(number::Rational::to_f64_lossy),
                nodes_processed: post_commit_metrics.nodes_processed(),
                dual_stall_epochs: tree.restart.monitor.dual_stall_epochs(),
            });
        let restart_decision = restart::evaluate_restart(
            &tree.coord,
            &tree.ctx_arc,
            &post_commit_metrics,
            mip_policy,
            tree.restart.restarts_done,
            tree.root.initial_root_dual.as_ref(),
            Some(&tree.restart.monitor),
        );
        match restart_decision {
            restart::RestartDecision::None => {}
            restart::RestartDecision::CleanFrontier => {
                match restart::root_restart::apply_clean_frontier_restart(
                    &mut tree.coord,
                    &tree.ctx_arc,
                    tree.root.basis.as_ref(),
                    mip_policy,
                    &mut global_metrics,
                ) {
                    restart::root_restart::CleanFrontierOutcome::Skipped => {}
                    restart::root_restart::CleanFrontierOutcome::Applied => {
                        tree.restart.restarts_done = tree.restart.restarts_done.saturating_add(1);
                        tree.coord.restart.nodes_processed_at_restart = tree
                            .prior
                            .metrics
                            .nodes_processed()
                            .saturating_add(global_metrics.nodes_processed());
                        tree.coord.restart.node_lp_at_restart = tree
                            .prior
                            .metrics
                            .phase_sub_ticks(metrics::Phase::NodeLp)
                            .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::NodeLp));
                        tree.restart.monitor.on_restart(
                            tree.coord.restart.node_lp_at_restart,
                            tree.coord.primal_dual.best_dual_bound.as_ref(),
                            tree.coord.primal_dual.incumbent.as_ref(),
                        );
                        let epoch_gen =
                            u32::try_from(tree.coord.restart.generation).unwrap_or(u32::MAX);
                        tree.barrier_runner.clean_frontier_epoch_sync(epoch_gen);
                    }
                    restart::root_restart::CleanFrontierOutcome::Closed => {
                        break;
                    }
                    restart::root_restart::CleanFrontierOutcome::Infeasible => {
                        exit = Some(restart::finalize::TreeExit::Infeasible);
                        break;
                    }
                }
            }
            restart::RestartDecision::RestartRoot => {
                exit = root_helpers::run_root_restart(
                    &mut tree,
                    None,
                    &env,
                    super::SearchAccounting {
                        global_clock: &mut global_clock,
                        global_metrics: &mut global_metrics,
                        heur_scheduler: &mut heur_scheduler,
                        heur_delta: &mut heur_delta,
                        observer,
                    },
                )?
                .into_exit();
                if exit.is_some() {
                    break;
                }
            }
        }
        let prev_paused_count =
            u64::try_from(paused_progress_before.as_ref().map_or(0, Vec::len)).unwrap_or(u64::MAX);
        if let Some(prev_paused) = paused_progress_before
            && matches!(restart_decision, restart::RestartDecision::None)
            && tree.coord.tree.frontier.len() == frontier_len_before_epoch
            && !summary.incumbent_improved
            && !summary.dual_bound_improved
            && global_metrics.simplex_pivots() == pivots_before_epoch
            && global_metrics.nodes_processed()
                <= nodes_before_epoch.saturating_add(prev_paused_count)
            && tree.coord.primal_dual.incumbent_rev == inc_rev_before_epoch
            && tree.coord.fixings.rev == fix_rev_before_epoch
            && tree.coord.tables.cuts.rev == pool_rev_before_epoch
        {
            let after_paused: Vec<_> = tree
                .coord
                .tree
                .paused_tasks
                .iter()
                .map(|p| {
                    (
                        p.node.id,
                        p.node.payload.deltas.len(),
                        p.node.bound.lower.clone(),
                        p.node
                            .payload
                            .basis
                            .as_ref()
                            .map(|b| Arc::clone(&b.snapshot)),
                        p.node
                            .payload
                            .completion_basis
                            .as_ref()
                            .map(|b| Arc::clone(&b.snapshot)),
                    )
                })
                .collect();
            if after_paused == prev_paused {
                exit = Some(restart::finalize::TreeExit::Stopped(
                    clock::StopReason::WorkLimit,
                ));
                break;
            }
        }
    }

    if let Some(restart::finalize::TreeExit::Stopped(reason)) = exit
        && env.mode == super::SolvePhaseMode::TreeQuantum
    {
        let status =
            commit::strict_anytime_stop_status(tree.coord.primal_dual.incumbent.as_ref(), reason);
        let inc_obj = tree
            .coord
            .primal_dual
            .incumbent
            .as_ref()
            .map(|i| i.point.objective.clone());
        let inc_clone = tree.coord.primal_dual.incumbent.clone();
        let best_dual_bound = tree.coord.primal_dual.best_dual_bound.clone();
        let final_basis = tree.root.basis.clone();
        let root_postsolve = Some(Arc::clone(&tree.root.initial_postsolve));
        let nodes_explored = global_metrics.nodes_processed();
        metrics_merge::merge_into_metrics(&mut tree.prior.metrics, &global_metrics);
        tree.prior.heur = heur_scheduler.clone();

        return Ok(super::ControlledSliceResult {
            result: super::SingleLevelResult {
                outcome: search::LevelOutcome {
                    level: active_level,
                    status,
                    best_dual_bound,
                    best_incumbent: inc_obj,
                    hold_state: search::HoldState::None,
                    nodes_explored,
                    work_spent_sub_ticks: global_clock.level_sub_ticks(),
                    incumbent_trail: search::IncumbentTrail::default(),
                },
                incumbent: inc_clone,
                ray: None,
                optimality: None,
                carryover: records::LevelCarryover {
                    final_basis,
                    surviving_cuts: pool::CutPool::with_capacity(0),
                    surviving_clauses: conflict::ConflictStore::with_limits(1, 1),
                    surviving_fixings: Vec::new(),
                    surviving_pseudocosts: None,
                    root_postsolve,
                    root_reduced_costs: None,
                    cached_reduced: None,
                },
                heur_delta,
                telemetry: records::LevelTelemetry {
                    metrics: global_metrics,
                    cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                    cumulative_stats: global_clock.cumulative_stats(),
                },
                cert: records::LevelCertResult {
                    #[cfg(feature = "vipr")]
                    vipr_status: vipr_bridge::stopped_vipr_status(
                        tree.prior.vipr_recorder.as_ref(),
                    ),
                    #[cfg(not(feature = "vipr"))]
                    vipr_status: if cert_pol.emit_vipr_certificate {
                        crate::ViprStatus::NotProven
                    } else {
                        crate::ViprStatus::NotRequested
                    },
                    #[cfg(feature = "vipr")]
                    vipr_proof: None,
                },
            },
            resumable: Some(super::ResumableBlockState::TreeSearch(Box::new(tree))),
        });
    }

    #[cfg(feature = "vipr")]
    let mut vipr_recorder = tree.prior.vipr_recorder;
    let candidate_ray = tree.coord.primal_dual.candidate_ray.take();

    let result = restart::finalize::finalize_tree_search(
        restart::finalize::TreeFinalizeInput {
            ctx: &tree.ctx_arc,
            #[cfg(feature = "vipr")]
            prob: env.prob,
            active_level,
            mip_policy,
            root: restart::finalize::TreeRootState {
                basis: tree.root.basis,
                reduced_costs: slice_policy::handoff_reduced_costs(
                    slice_policy::Formulation::of(&tree.ctx_arc, &tree.root.initial_postsolve),
                    tree.rc_handoff.root,
                    tree.rc_handoff.entry,
                ),
                postsolve: Some(tree.root.initial_postsolve),
                dual_bound: tree.root.initial_root_dual,
            },
            exit,
            candidate_ray,
            #[cfg(not(feature = "vipr"))]
            cert_pol,
            table_retention: env.table_retention,
            cancel,
        },
        tree.coord,
        global_clock,
        global_metrics,
        (heur_scheduler, heur_delta),
        #[cfg(feature = "vipr")]
        vipr_recorder.as_mut(),
        observer,
    )?;

    Ok(super::ControlledSliceResult {
        result,
        resumable: None,
    })
}
