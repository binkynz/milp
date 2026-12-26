//! Single-level `EpochCoordinator` loop driving Node 0 -> B&C epochs -> Restarts -> Solution Polish.

use std::sync::Arc;

use milp_core::{clock, domain, exec, problem, proof, row_origin, space};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{cert_policy, cut, metrics};
use milp_model::lp_bridge::{basis, direct};
use milp_model::{ablation, policy};
use milp_presolve::postsolve;

use crate::branch::{self, pseudocost, reduced_costs, state};
#[cfg(feature = "vipr")]
use crate::vipr_bridge;

pub(crate) mod metrics_merge;
mod root_helpers;
mod root_outcomes;
mod root_stage;
mod setup;
mod slice_policy;
mod tree_loop;

#[cfg(test)]
mod tests;

use crate::{
    self as search, barrier, clock_merge, commit, cut_carry, holds, pure_lp, restart, root,
};

/// Search-loop accounting bundles charged and observed across root and restart stages.
pub(crate) struct SearchAccounting<'a> {
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) global_metrics: &'a mut metrics::Metrics,
    pub(crate) heur_scheduler: &'a mut heur::scheduler::HeurScheduler,
    pub(crate) heur_delta: &'a mut heur::scheduler::SchedulerDelta,
    pub(crate) observer: &'a mut dyn search::SearchObserver,
}

/// Execution phase mode for a single-level solve invocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SolvePhaseMode {
    /// Full Node 0 + branch-and-cut tree search.
    #[default]
    Full,
    /// Root-only initialization pass: presolve, root LP, and cheap constructive/rounding
    /// initialization without cuts, strong branching, sub-MIPs, or tree search.
    RootInit,
    /// Bounded tree-search quantum slice across decoupled blocks: suspends cleanly on
    /// stop without running end-of-search solution polishing.
    TreeQuantum,
}

/// Reduced-space formulation and persistent tree-search tables preserved across quantum
/// slices of the same block within one lexicographic objective level.
#[derive(Clone)]
pub(crate) struct CachedReducedState {
    pub(crate) ctx: Arc<state::LevelContext>,
    pub(crate) pseudocost_table: Option<Arc<branch::PseudocostTable>>,
    pub(crate) orig_fixings: Vec<reduced_costs::GlobalFixing>,
}

/// Suspended Node 0 root-stage state preserved across quantum slices.
pub(crate) struct ResumableRootStageState {
    pub(crate) suspended: root::SuspendedRootStage,
    pub(crate) prior_metrics: metrics::Metrics,
    pub(crate) prior_heur: heur::scheduler::HeurScheduler,
}

/// Completed Node 0 [`root::RootReadyState`] preserved between `RootInit` and `EpochTreeSearch`.
pub(crate) struct ResumableReadyState {
    pub(crate) ready: root::RootReadyState,
    pub(crate) prior_metrics: metrics::Metrics,
    pub(crate) prior_heur: heur::scheduler::HeurScheduler,
}

/// Whether static pairwise binary lex cuts for the active formulation have been emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StaticLexEmission {
    Pending,
    Emitted,
}

pub(crate) struct DeferredRootPolish {
    lowered: Arc<direct::LoweredModel>,
    basis: basis::BasisState,
    deltas: Vec<(problem::column::Id, domain::Side, i64)>,
    cuts: Vec<(row_origin::StampedPoolRef, cut::Cut)>,
}

pub(crate) mod records;

/// Suspended `EpochTreeSearch` state preserved across `TreeQuantum` slices.
pub(crate) struct ResumableTreeState {
    pub(crate) ctx_arc: Arc<state::LevelContext>,
    pub(crate) coord: commit::CoordinatorState,
    pub(crate) barrier_runner: barrier::BarrierRunner,
    pub(crate) steering: pseudocost::SteeringTable,
    pub(crate) root: records::RootCarryover,
    pub(crate) rc_handoff: records::ReducedCostHandoff,
    pub(crate) symmetry: records::SymmetryRuntime,
    pub(crate) restart: records::RestartRuntime,
    pub(crate) prior: records::PriorTreeState,
}

/// Resumable single-block execution state conserved across `MULTI_BLOCK_PASSES`.
pub(crate) enum ResumableBlockState {
    RootStage(Box<ResumableRootStageState>),
    ReadyForTree(Box<ResumableReadyState>),
    TreeSearch(Box<ResumableTreeState>),
}

impl ResumableBlockState {
    /// Extracts persistent working-space tables before transitioning across lexicographic levels.
    pub(crate) fn extract_working_tables(
        self,
        clone_state: &mut holds::LexWorkingClone,
        cached_reduced: &mut Option<CachedReducedState>,
    ) {
        match self {
            Self::RootStage(_) | Self::ReadyForTree(_) => {}
            Self::TreeSearch(tree) => {
                clone_state.carried_basis = tree.root.basis;
                clone_state.carried_cuts =
                    Arc::unwrap_or_clone(tree.coord.tables.cuts.into_shared());
                clone_state.carried_clauses =
                    Arc::unwrap_or_clone(tree.coord.tables.clauses.into_shared());
                clone_state.carried_fixings = tree
                    .coord
                    .fixings
                    .table
                    .shared()
                    .active_slice(tree.ctx_arc.objective.active_level, None);
                clone_state.carried_pseudocosts = Some(tree.coord.tables.pending_pseudocosts);
                if tree.coord.primal_dual.incumbent.is_some() {
                    clone_state.carried_incumbent = tree.coord.primal_dual.incumbent;
                }
                *cached_reduced = Some(CachedReducedState {
                    ctx: tree.ctx_arc,
                    pseudocost_table: Some(tree.coord.tables.pseudocosts.into_shared()),
                    orig_fixings: tree.coord.fixings.orig_fixings,
                });
            }
        }
    }
}

/// Quantum-slice execution controls passed into [`solve_single_level_with_control`].
pub(crate) struct SliceControl {
    pub(crate) mode: SolvePhaseMode,
    pub(crate) cached_reduced: Option<CachedReducedState>,
    pub(crate) table_retention: restart::finalize::TableRetention,
    pub(crate) resumable: Option<ResumableBlockState>,
}

/// Single-level solve request built by `levels` and executed by [`solve_single_level`].
pub(crate) struct SingleLevelInput {
    pub(crate) clone_state: holds::LexWorkingClone,
    /// Root basis renamed from another formulation onto the working problem, used ahead of
    /// `clone_state.carried_basis`.
    pub(crate) projected_basis: Option<postsolve::ProblemBasis>,
    pub(crate) active_level: problem::objective::LevelId,
    pub(crate) held_limits: Vec<space::hold::Hold>,
    pub(crate) exact_held: Vec<number::Rational>,
    pub(crate) warm_start_points: Vec<Vec<number::Rational>>,
    pub(crate) historical_sub_ticks: u64,
    pub(crate) historical_stats: clock::UnweightedStats,
    pub(crate) ablation: ablation::AblationOverrides,
}

/// Complete single-level solve result carrying artifacts for `LexWorkingClone`.
pub(crate) struct SingleLevelResult {
    pub(crate) outcome: search::LevelOutcome,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    pub(crate) ray: Option<proof::Ray>,
    pub(crate) optimality: Option<proof::Optimality>,
    pub(crate) carryover: records::LevelCarryover,
    pub(crate) heur_delta: heur::scheduler::SchedulerDelta,
    pub(crate) telemetry: records::LevelTelemetry,
    pub(crate) cert: records::LevelCertResult,
}

/// Result returned by [`solve_single_level_with_control`] carrying optional suspended state.
pub(crate) struct ControlledSliceResult {
    pub(crate) result: SingleLevelResult,
    pub(crate) resumable: Option<ResumableBlockState>,
}

/// Runs presolve, pure-LP fast path, Node 0 root stage, epoch B&C loop, restarts, and optional
/// solution polishing for one objective level under strict anytime guarantees.
pub(crate) fn solve_single_level(
    input: SingleLevelInput,
    mip_policy: &policy::MipPolicy,
    execution: &exec::Execution,
    cancel: Option<&clock::CancelToken>,
    observer: &mut dyn search::SearchObserver,
) -> Result<SingleLevelResult, search::SearchError> {
    let controlled = solve_single_level_with_control(
        input,
        SliceControl {
            mode: SolvePhaseMode::Full,
            cached_reduced: None,
            table_retention: restart::finalize::TableRetention::OnlyWhenIdentity,
            resumable: None,
        },
        mip_policy,
        execution,
        cancel,
        observer,
    )?;

    Ok(controlled.result)
}

/// Runs one full or root-init slice of a single objective level while optionally reusing a
/// cached reduced-space formulation and preserving working-space tables across quantum slices.
pub(crate) fn solve_single_level_with_control(
    input: SingleLevelInput,
    mut control: SliceControl,
    mip_policy: &policy::MipPolicy,
    execution: &exec::Execution,
    cancel: Option<&clock::CancelToken>,
    observer: &mut dyn search::SearchObserver,
) -> Result<ControlledSliceResult, search::SearchError> {
    let prob = Arc::new(input.clone_state.current_problem.clone());
    let active_level = input.active_level;
    let mut global_clock = clock::GlobalClock::with_historical(
        mip_policy.execution.family_weights(),
        input.historical_sub_ticks,
        input.historical_stats,
    );
    let mut global_metrics = metrics::Metrics::new();
    let heur_scheduler = match &control.resumable {
        Some(ResumableBlockState::RootStage(s)) => s.prior_heur.clone(),
        Some(ResumableBlockState::ReadyForTree(s)) => s.prior_heur.clone(),
        Some(ResumableBlockState::TreeSearch(s)) => s.prior.heur.clone(),
        None => {
            let mut sched = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
            sched.set_ablation_overrides(input.ablation.clone());
            sched
        }
    };
    let heur_delta = heur::scheduler::SchedulerDelta::new();
    let cert_pol = cert_policy::CertificationPolicy::from_policy(mip_policy.cert);

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, &global_clock, cancel)
    {
        let mut res = restart::finalize::finalize_early_result(
            active_level,
            search::SolveStatus::UnsettledStopped { reason },
            input,
            heur_delta,
            global_metrics,
            &global_clock,
            cert_pol,
        );
        res.carryover.cached_reduced = control.cached_reduced;
        return Ok(ControlledSliceResult {
            result: res,
            resumable: control.resumable,
        });
    }

    if matches!(control.resumable, Some(ResumableBlockState::TreeSearch(_)))
        && let Some(ResumableBlockState::TreeSearch(tree)) = control.resumable.take()
    {
        return tree_loop::resume_tree_search(
            *tree,
            tree_loop::TreeResumeEnv {
                #[cfg(feature = "vipr")]
                prob: &prob,
                active_level,
                mode: control.mode,
                table_retention: control.table_retention,
                mip_policy,
                cancel,
                #[cfg(not(feature = "vipr"))]
                cert_pol,
            },
            global_clock,
            global_metrics,
            heur_scheduler,
            heur_delta,
            observer,
        );
    }

    #[cfg(feature = "vipr")]
    let mut vipr_recorder =
        vipr_bridge::init_tree_vipr_state(cert_pol, &prob, active_level, mip_policy)?;

    if control.resumable.is_none()
        && pure_lp::eligibility::is_pure_lp_eligible(&prob, mip_policy, &input.held_limits)
    {
        return setup::run_pure_lp_fast_path(
            input,
            setup::LevelSetupEnv {
                prob: &prob,
                active_level,
                mip_policy,
                execution,
                cert_pol,
                cancel,
                cached_reduced: control.cached_reduced,
            },
            &mut global_clock,
            &mut global_metrics,
            heur_delta,
            observer,
        );
    }

    let mut pre_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let prepared = match setup::build_or_reuse_level_ctx(
        input,
        setup::LevelSetupEnv {
            prob: &prob,
            active_level,
            mip_policy,
            execution,
            cert_pol,
            cancel,
            cached_reduced: control.cached_reduced,
        },
        setup::LevelSetupAccounting {
            global_clock: &mut global_clock,
            global_metrics: &mut global_metrics,
            heur_scheduler: &heur_scheduler,
            heur_delta,
            pre_clk: &mut pre_clk,
            #[cfg(feature = "vipr")]
            vipr_recorder: &mut vipr_recorder,
            observer,
        },
    )? {
        setup::SetupOutcome::Finished(done) => return Ok(*done),
        setup::SetupOutcome::Ready(ready) => *ready,
    };

    let initial_postsolve = Arc::clone(&prepared.ctx_arc.problems.postsolve);
    let root_stage::ReadyForTreeData {
        ready,
        context:
            self::root_stage::ReadyContext {
                ctx_arc,
                mut input,
                fixings_table,
                initial_postsolve,
                carried_pseudocost_table,
                carried_orig_fixings,
            },
        accounting:
            self::root_stage::ReadyAccounting {
                prior_metrics,
                prior_heur,
                mut global_clock,
                mut global_metrics,
                mut heur_scheduler,
                mut heur_delta,
                #[cfg(feature = "vipr")]
                vipr_recorder,
            },
    } = match root_stage::run_root_stage_or_resume(
        root_stage::RootStageExecEnv {
            #[cfg(feature = "vipr")]
            prob: &prob,
            active_level,
            mode: control.mode,
            table_retention: control.table_retention,
            mip_policy,
            cert_pol,
            execution,
            cancel,
        },
        root_stage::RootStageInputs {
            ctx_arc: prepared.ctx_arc,
            input: prepared.input,
            fixings_table: prepared.fixings_table,
            initial_postsolve,
            carried_pseudocost_table: prepared.carried_pseudocost_table,
            carried_orig_fixings: prepared.carried_orig_fixings,
            resumable: control.resumable.take(),
        },
        root_stage::RootStageAccounting {
            global_clock,
            global_metrics,
            heur_scheduler,
            heur_delta: prepared.heur_delta,
            pre_clk,
            #[cfg(feature = "vipr")]
            vipr_recorder,
        },
        observer,
    )? {
        root_stage::RootStageDispatch::Finished(done) => return Ok(*done),
        root_stage::RootStageDispatch::Ready(data) => *data,
    };

    let lowered = ready.model.lowered;
    let frontier = ready.frontier;
    let root_basis = ready.model.root_basis;
    let root_primals = ready.model.root_primals;
    let root_lb = ready.bounds.best_dual_bound;
    let root_inc = ready.bounds.incumbent;
    let root_reduced_costs = ready.model.root_reduced_costs;
    let zero_root_flags = ready.handoff.zero_root_flags;
    let root_deltas = ready.handoff.root_deltas;
    let root_cuts = ready.handoff.root_cuts;
    let initial_worker0_lp = ready.handoff.initial_worker0_lp;
    let root_completion = ready.completion;
    let candidate_ray = ready.bounds.candidate_ray;

    let mut initial_kernel_pool = Vec::new();
    for vi in &ready.bounds.verified_incumbents {
        if let Some(crushed) = commit::crush_incumbent_for_pool(&ctx_arc, vi) {
            initial_kernel_pool.push(crushed);
        }
    }
    if let Some(ref inc) = root_inc
        && let Some(crushed) = commit::crush_incumbent_for_pool(&ctx_arc, inc)
    {
        initial_kernel_pool.push(crushed);
    }
    let mut carry_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    cut_carry::retire_unused(
        &mut input.clone_state.carried_cuts,
        input.clone_state.carried_below,
        &mut carry_clk,
    );
    let spent = clock_merge::merge_pending(&mut carry_clk, &mut global_clock);
    global_metrics.record_phase(metrics::Phase::RestartLexHandoff, spent);
    let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: *mip_policy,
        frontier,
        cut_pool: input.clone_state.carried_cuts,
        fixings: fixings_table,
        incumbent: root_inc,
        incumbent_kernel_pool: initial_kernel_pool,
        best_dual_bound: root_lb.clone(),
        held_limits: input.exact_held,
        root_primals,
    });
    coord.primal_dual.held_level_ids = input
        .held_limits
        .iter()
        .map(space::hold::Hold::level)
        .collect();
    coord.primal_dual.candidate_ray = candidate_ray;
    if input.clone_state.carried_clauses.unit_count() > 0
        || input.clone_state.carried_clauses.live_multi_count() > 0
    {
        coord
            .tables
            .replace_clauses(input.clone_state.carried_clauses);
    }
    restore_carried_pseudocosts(
        &mut coord,
        carried_pseudocost_table,
        input.clone_state.carried_pseudocosts.as_ref(),
        mip_policy,
    );
    let carried_steering_pending = input.clone_state.carried_pseudocosts;
    if !carried_orig_fixings.is_empty() {
        coord.fixings.orig_fixings = carried_orig_fixings;
    }
    if coord.primal_dual.incumbent.is_some() {
        let _ = commit::verify::apply_incumbent_reduced_cost_fixings(
            &mut coord,
            &ctx_arc,
            mip_policy,
            root_reduced_costs.as_ref(),
        );
    }
    let solve_id = execution.next_solve_id();
    let mut barrier_runner = barrier::BarrierRunner::new_with_lowered(
        execution.clone(),
        solve_id,
        &ctx_arc,
        Arc::clone(&lowered),
        root_basis.as_ref(),
        mip_policy,
        0,
    )?;
    if let Some((init_lp, init_cuts)) = initial_worker0_lp {
        barrier_runner = barrier_runner.with_initial_worker0_lp(init_lp, init_cuts);
    }
    barrier_runner = barrier_runner.with_root_completion(root_completion);
    if zero_root_flags {
        barrier_runner.reset_root_cut_flags(mip_policy.cuts.strategy);
    }

    let mut steering = pseudocost::SteeringTable::new();
    if let Some(ref pending) = carried_steering_pending {
        steering.apply_pending(pending);
    }

    let initial_root_dual = root_lb;
    barrier_runner.sync_steering(&mut steering);

    let root_sub_mip_sub_ticks = prior_metrics
        .phase_sub_ticks(metrics::Phase::SubMip)
        .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::SubMip));
    let restart_monitor = restart::RestartMonitor::new(
        prior_metrics
            .phase_sub_ticks(metrics::Phase::NodeLp)
            .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::NodeLp)),
        coord.primal_dual.best_dual_bound.as_ref(),
        coord.primal_dual.incumbent.as_ref(),
    );
    let deferred_root_polish = if !cert_pol.emit_vipr_certificate {
        root_basis.as_ref().map(|bas| DeferredRootPolish {
            lowered: Arc::clone(&lowered),
            basis: bas.clone(),
            deltas: root_deltas,
            cuts: root_cuts,
        })
    } else {
        None
    };
    let mut tree_state = ResumableTreeState {
        ctx_arc,
        coord,
        barrier_runner,
        steering,
        root: records::RootCarryover {
            basis: root_basis,
            deferred_polish: deferred_root_polish,
            initial_postsolve,
            initial_root_dual,
            sub_mip_sub_ticks: root_sub_mip_sub_ticks,
        },
        rc_handoff: records::ReducedCostHandoff {
            root: root_reduced_costs,
            entry: None,
        },
        symmetry: records::SymmetryRuntime::default(),
        restart: records::RestartRuntime {
            restarts_done: 0,
            monitor: restart_monitor,
            pending_root: None,
        },
        prior: records::PriorTreeState {
            metrics: prior_metrics,
            heur: prior_heur,
            #[cfg(feature = "vipr")]
            vipr_recorder,
        },
    };
    if tree_state.ctx_arc.symmetry.is_some() {
        let mut root_sym_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        root_helpers::emit_static_lex_cuts_into_coord(
            &mut tree_state.coord,
            &tree_state.ctx_arc,
            mip_policy,
            &mut root_sym_clk,
        );
        let sd = root_sym_clk.take_delta();
        global_metrics.record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
        global_clock.merge_deltas([sd]);
        tree_state.symmetry.lex_cuts = StaticLexEmission::Emitted;
    }
    let env = tree_loop::TreeResumeEnv {
        #[cfg(feature = "vipr")]
        prob: &prob,
        active_level,
        mode: control.mode,
        table_retention: control.table_retention,
        mip_policy,
        cancel,
        #[cfg(not(feature = "vipr"))]
        cert_pol,
    };

    let initial_restart = if restart::should_restart_at_tree_entry(
        &tree_state.coord,
        &tree_state.ctx_arc,
        mip_policy,
        tree_state.restart.restarts_done,
    ) {
        root_helpers::run_root_restart(
            &mut tree_state,
            None,
            &env,
            SearchAccounting {
                global_clock: &mut global_clock,
                global_metrics: &mut global_metrics,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer,
            },
        )?
    } else {
        slice_policy::RestartStep::Continue
    };

    tree_loop::run_tree_search_loop(
        tree_state,
        initial_restart,
        env,
        global_clock,
        global_metrics,
        (heur_scheduler, heur_delta),
        observer,
    )
}

fn restore_carried_pseudocosts(
    coord: &mut commit::CoordinatorState,
    carried_table: Option<Arc<branch::PseudocostTable>>,
    carried_pending: Option<&pseudocost::PendingPseudocostUpdates>,
    mip_policy: &policy::MipPolicy,
) {
    let mut flushed = carried_pending
        .filter(|pending| {
            !pending.observations.is_empty()
                || !pending.sb_rounds.is_empty()
                || pending.cooldown_steps > 0
        })
        .cloned();
    let pseudocosts = &mut coord.tables.pseudocosts;
    match (carried_table, &mut flushed) {
        (None, None) => {}
        (Some(carried), None) => pseudocosts.replace(carried),
        (carried, Some(pending)) => pseudocosts.mutate(None, |table| {
            if let Some(carried) = carried {
                *table = Arc::unwrap_or_clone(carried);
            }
            pending.flush_into(
                table,
                mip_policy.branch.scoring,
                mip_policy.branch.sb_backoff,
            );
        }),
    }
}
