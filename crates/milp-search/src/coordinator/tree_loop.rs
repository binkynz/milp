//! Main epoch-based tree search loop, restart dispatch, and level completion handling.

use milp_core::{clock, problem};
use milp_heur as heur;
use milp_model::kernel::{cert_policy, metrics, regime};
use milp_model::policy;

use super::records;
use super::root_helpers;
use super::slice_policy;
#[cfg(feature = "vipr")]
use crate::vipr_bridge;
use crate::{self as search, barrier, commit, epoch, node_tasks, restart};

mod steps;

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
    tree: super::ResumableTreeState,
    initial_restart: slice_policy::RestartStep,
    env: TreeResumeEnv<'_>,
    global_clock: clock::GlobalClock,
    global_metrics: metrics::Metrics,
    (heur_scheduler, heur_delta): (
        heur::scheduler::HeurScheduler,
        heur::scheduler::SchedulerDelta,
    ),
    observer: &mut dyn search::SearchObserver,
) -> Result<super::ControlledSliceResult, search::SearchError> {
    #[cfg(feature = "vipr")]
    let cert_pol = cert_policy::CertificationPolicy::from_policy(env.mip_policy.cert);
    #[cfg(not(feature = "vipr"))]
    let cert_pol = env.cert_pol;
    let mut search_loop = TreeLoop {
        lazy_has_frac: records::has_fractional_family(&tree.ctx_arc.problems.original_problem),
        tree,
        env,
        cert_pol,
        global_clock,
        global_metrics,
        heur_scheduler,
        heur_delta,
    };

    let mut exit = initial_restart.into_exit();
    // A restart at tree entry can end the search, so the tree stage is never entered.
    if exit.is_none() {
        observer.on_event(&search::SearchEvent::StageEntered {
            stage: search::DriverStage::EpochTreeSearch,
            level: search_loop.env.active_level,
        });
        exit = search_loop.run(observer)?;
    }

    search_loop.finish(exit, observer)
}

/// What one iteration of the tree loop leaves to do.
enum Iteration {
    Next,
    /// The loop ends: for the given reason, or because the frontier closed.
    Done(Option<restart::finalize::TreeExit>),
}

impl Iteration {
    const fn stopped(reason: clock::StopReason) -> Self {
        Self::Done(Some(restart::finalize::TreeExit::Stopped(reason)))
    }
}

/// Tree state and accounting owned by one run of the epoch loop.
struct TreeLoop<'a> {
    tree: super::ResumableTreeState,
    env: TreeResumeEnv<'a>,
    cert_pol: cert_policy::CertificationPolicy,
    lazy_has_frac: bool,
    global_clock: clock::GlobalClock,
    global_metrics: metrics::Metrics,
    heur_scheduler: heur::scheduler::HeurScheduler,
    heur_delta: heur::scheduler::SchedulerDelta,
}

impl TreeLoop<'_> {
    /// Runs epochs until the frontier closes, returning the reason of any earlier exit.
    fn run(
        &mut self,
        observer: &mut dyn search::SearchObserver,
    ) -> Result<Option<restart::finalize::TreeExit>, search::SearchError> {
        loop {
            if let Iteration::Done(exit) = self.iterate(observer)? {
                return Ok(exit);
            }
        }
    }

    /// Resumes a suspended root restart, or runs one epoch with its commit and restart decision.
    fn iterate(
        &mut self,
        observer: &mut dyn search::SearchObserver,
    ) -> Result<Iteration, search::SearchError> {
        if self.is_closed() {
            return Ok(Iteration::Done(None));
        }
        let mip_policy = self.env.mip_policy;
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, &self.global_clock, self.env.cancel)
        {
            return Ok(Iteration::stopped(reason));
        }
        if let Some(pending) = self.tree.restart.pending_root.take() {
            let (tree, env, acct) = self.split(observer);
            let exit = root_helpers::run_root_restart(tree, Some(pending), env, acct)?.into_exit();
            return Ok(exit.map_or(Iteration::Next, |exit| Iteration::Done(Some(exit))));
        }
        let est_mem = (self.tree.coord.tree.open.queued_len() as u64).saturating_mul(2_048);
        if est_mem >= mip_policy.search.epoch.tree_memory_limit.get() {
            return Ok(Iteration::stopped(clock::StopReason::MemoryLimit));
        }
        let mut combined_metrics = self.lifetime_metrics();
        if self.count_limit_reached(&combined_metrics) {
            return Ok(Iteration::stopped(clock::StopReason::WorkLimit));
        }
        if let Some(reason) = steps::maybe_run_tree_symmetry(
            &mut self.tree,
            self.cert_pol,
            mip_policy,
            self.env.cancel,
            &mut self.global_clock,
            &mut self.global_metrics,
            &mut combined_metrics,
        )? {
            return Ok(Iteration::stopped(reason));
        }

        let mark = steps::EpochMark::of(&self.tree, &self.global_metrics);
        let regime = self.enter_epoch(&combined_metrics);
        let Some(plan) = self.plan_epoch(&combined_metrics, regime) else {
            return Ok(Iteration::Done(None));
        };
        let results = self.run_workers(&plan, &combined_metrics, regime)?;
        if results.is_empty() && clock::CancelToken::any_cancelled(self.env.cancel) {
            return Ok(Iteration::stopped(clock::StopReason::Cancelled));
        }
        let summary = self.commit_results(results, observer)?;
        let restart_decision = self.record_epoch(&summary);
        let (tree, env, acct) = self.split(observer);
        match steps::handle_restart_decision(restart_decision, tree, env, acct)? {
            steps::RestartLoopAction::Continue => {}
            steps::RestartLoopAction::Break => return Ok(Iteration::Done(None)),
            steps::RestartLoopAction::Exit(exit) => return Ok(Iteration::Done(Some(exit))),
        }
        if matches!(restart_decision, restart::RestartDecision::None)
            && !summary.incumbent_improved
            && !summary.dual_bound_improved
            && mark.is_unchanged(&self.tree, &self.global_metrics)
        {
            return Ok(Iteration::stopped(clock::StopReason::WorkLimit));
        }

        Ok(Iteration::Next)
    }

    /// Splits the loop into the tree, its environment, and the accounting a restart charges.
    fn split<'s>(
        &'s mut self,
        observer: &'s mut dyn search::SearchObserver,
    ) -> (
        &'s mut super::ResumableTreeState,
        &'s TreeResumeEnv<'s>,
        super::SearchAccounting<'s>,
    ) {
        (
            &mut self.tree,
            &self.env,
            super::SearchAccounting {
                global_clock: &mut self.global_clock,
                global_metrics: &mut self.global_metrics,
                heur_scheduler: &mut self.heur_scheduler,
                heur_delta: &mut self.heur_delta,
                observer,
            },
        )
    }

    /// Whether no node is left, or the dual bound meets the incumbent.
    fn is_closed(&self) -> bool {
        let coord = &self.tree.coord;
        if coord.tree.open.is_empty_ignoring_proof() {
            return true;
        }
        if let (Some(lb), Some(inc)) = (
            &coord.primal_dual.best_dual_bound,
            &coord.primal_dual.incumbent,
        ) {
            *lb >= inc.point.objective && !self.lazy_has_frac
        } else {
            false
        }
    }

    /// Metrics of this slice on top of those of earlier slices.
    fn lifetime_metrics(&self) -> metrics::Metrics {
        let mut combined = self.tree.prior.metrics.clone();
        super::merge_into_metrics(&mut combined, &self.global_metrics);
        combined
    }

    fn count_limit_reached(&self, combined_metrics: &metrics::Metrics) -> bool {
        let budgets = &self.env.mip_policy.search.budgets;
        budgets
            .node_limit
            .is_some_and(|cap| combined_metrics.nodes_processed() >= cap.get())
            || budgets
                .solution_limit
                .is_some_and(|cap| self.tree.coord.primal_dual.solutions_found >= cap.get())
    }

    /// Refreshes heuristic credits and points the frontier and workers at the epoch's regime.
    fn enter_epoch(&mut self, combined_metrics: &metrics::Metrics) -> regime::SearchRegime {
        let tree = &mut self.tree;
        let barrier_regime =
            epoch::epoch_regime(&tree.coord, combined_metrics, &self.heur_scheduler);
        self.heur_scheduler.refresh_credits(
            combined_metrics,
            &barrier_regime,
            &self.env.mip_policy.heur,
            // Lifetime sub-MIP work the tree pool is not charged for: the root's, plus the tree's up
            // to the matched ceiling. It only offsets spend; unspent exemption adds no credit.
            tree.root
                .sub_mip_sub_ticks
                .saturating_add(epoch::matched_lns_sub_ticks(
                    combined_metrics,
                    &barrier_regime,
                )),
            tree.coord.primal_dual.incumbent_kernel_pool.len(),
            tree.barrier_runner.num_workers(),
        );
        steps::sync_regime(tree, barrier_regime, combined_metrics.nodes_processed());

        barrier_regime
    }

    /// Assigns the next epoch's work, `None` when no worker has any.
    fn plan_epoch(
        &mut self,
        combined_metrics: &metrics::Metrics,
        search_regime: regime::SearchRegime,
    ) -> Option<epoch::EpochPlan> {
        let mip_policy = self.env.mip_policy;
        let tree = &mut self.tree;
        let tree_family_tracker = tree.barrier_runner.tree_family_tracker();
        let plan = epoch::plan_epoch_with_tracker(
            epoch::EpochPlanInput {
                epoch_index: tree.coord.epoch_index,
                num_workers: tree.barrier_runner.num_workers(),
                open: &mut tree.coord.tree.open,
                bounds: epoch::EpochPlanBounds {
                    best_incumbent: tree.coord.primal_dual.incumbent.as_ref(),
                    best_dual_bound: tree.coord.primal_dual.best_dual_bound.as_ref(),
                    incumbent_pool_len: tree.coord.primal_dual.incumbent_kernel_pool.len(),
                },
                telemetry: epoch::EpochPlanTelemetry {
                    search_regime,
                    search_metrics: combined_metrics,
                    heur_scheduler: &self.heur_scheduler,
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

        (!plan.assignments.is_empty()).then_some(plan)
    }

    /// Runs the planned assignments against a shared snapshot of the tree.
    fn run_workers(
        &self,
        plan: &epoch::EpochPlan,
        combined_metrics: &metrics::Metrics,
        search_regime: regime::SearchRegime,
    ) -> Result<Vec<node_tasks::WorkerTaskResult>, search::SearchError> {
        let tree = &self.tree;
        let mip_policy = self.env.mip_policy;
        // The commit writes the shared tables in place, so the view must not outlive this call.
        let view = tree
            .barrier_runner
            .build_epoch_view(barrier::EpochViewInput {
                coord: &tree.coord,
                ctx: &tree.ctx_arc,
                mip_policy,
                metrics: combined_metrics,
                heur_scheduler: &self.heur_scheduler,
                search_regime,
                global_clock: &self.global_clock,
                plan,
                #[cfg(feature = "vipr")]
                vipr_rec: tree
                    .prior
                    .vipr_recorder
                    .as_ref()
                    .and_then(vipr_bridge::TreeViprState::as_active),
            })?;

        // A level limit only pauses the tree, so its overrun carries over; the solve's own does not.
        let limit_remaining = mip_policy.execution.work_limit.map(|limit| {
            limit
                .sub_ticks()
                .saturating_sub(self.global_clock.cumulative_sub_ticks())
        });
        tree.barrier_runner
            .run_epoch(plan, &view, limit_remaining, self.env.cancel)
    }

    /// Commits the epoch in worker order and acts on what it improved.
    fn commit_results(
        &mut self,
        results: Vec<node_tasks::WorkerTaskResult>,
        observer: &mut dyn search::SearchObserver,
    ) -> Result<commit::epoch::CommitSummary, search::SearchError> {
        let mip_policy = self.env.mip_policy;
        let tree = &mut self.tree;
        let summary = commit::epoch::commit_barrier_epoch(
            &mut tree.coord,
            &tree.ctx_arc,
            mip_policy,
            results,
            commit::epoch::CommitTargets {
                global_clock: &mut self.global_clock,
                global_metrics: &mut self.global_metrics,
                heur_scheduler: &mut self.heur_scheduler,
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
        self.heur_delta.merge(&summary.heur_delta);
        if summary.dual_bound_improved {
            self.heur_scheduler
                .notify_dual_bound_improved(&mip_policy.heur.submip);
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
                tree,
                mip_policy,
                self.env.cancel,
                &mut self.global_clock,
                &mut self.global_metrics,
            )?;
        }
        tree.barrier_runner.sync_steering(&mut tree.steering);

        Ok(summary)
    }

    /// Records the epoch's progress in the restart monitor and evaluates the restart triggers.
    fn record_epoch(&mut self, summary: &commit::epoch::CommitSummary) -> restart::RestartDecision {
        let mip_policy = self.env.mip_policy;
        let post_commit_metrics = self.lifetime_metrics();
        let tree = &mut self.tree;
        let post_commit_regime =
            epoch::epoch_regime(&tree.coord, &post_commit_metrics, &self.heur_scheduler);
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
            restart::EpochProgress::from_summary(summary),
            ref_work_sub,
        );
        steps::sync_regime(
            tree,
            post_commit_regime,
            post_commit_metrics.nodes_processed(),
        );

        restart::evaluate_restart(
            &tree.coord,
            &tree.ctx_arc,
            &post_commit_metrics,
            mip_policy,
            tree.restart.restarts_done,
            tree.root.initial_root_dual.as_ref(),
            Some(&tree.restart.monitor),
        )
    }

    /// Suspends the tree of a stopped quantum slice, or finalizes the level.
    fn finish(
        self,
        exit: Option<restart::finalize::TreeExit>,
        observer: &mut dyn search::SearchObserver,
    ) -> Result<super::ControlledSliceResult, search::SearchError> {
        let Self {
            mut tree,
            env,
            cert_pol,
            global_clock,
            global_metrics,
            heur_scheduler,
            heur_delta,
            ..
        } = self;
        if let Some(restart::finalize::TreeExit::Stopped(reason)) = exit
            && env.mode == super::SolvePhaseMode::TreeQuantum
        {
            return Ok(steps::build_quantum_stop_result(
                tree,
                env.active_level,
                reason,
                cert_pol,
                global_clock,
                global_metrics,
                (heur_scheduler, heur_delta),
            ));
        }

        #[cfg(feature = "vipr")]
        let mut vipr_recorder = tree.prior.vipr_recorder;
        let candidate_ray = tree.coord.primal_dual.candidate_ray.take();

        let result = restart::finalize::finalize_tree_search(
            restart::finalize::TreeFinalizeInput {
                ctx: &tree.ctx_arc,
                #[cfg(feature = "vipr")]
                prob: env.prob,
                active_level: env.active_level,
                mip_policy: env.mip_policy,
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
                cancel: env.cancel,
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
}
