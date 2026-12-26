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

mod root_helpers;
mod root_outcomes;
mod root_stage;
mod setup;
mod slice_policy;
mod tree_entry;
mod tree_loop;

#[cfg(test)]
mod tests;

use crate::{self as search, barrier, commit, cut_carry, holds, pure_lp, restart, root};

/// Search-loop accounting bundles charged and observed across root and restart stages.
pub(crate) struct SearchAccounting<'a> {
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) global_metrics: &'a mut metrics::Metrics,
    pub(crate) heur_scheduler: &'a mut heur::scheduler::HeurScheduler,
    pub(crate) heur_delta: &'a mut heur::scheduler::SchedulerDelta,
    pub(crate) observer: &'a mut dyn search::SearchObserver,
}

/// Adds the totals of `src` to `dst`, taking the latest tree progress.
pub(crate) fn merge_into_metrics(dst: &mut metrics::Metrics, src: &metrics::Metrics) {
    let delta = metrics::MetricsDelta {
        phase_sub_ticks: *src.all_phase_sub_ticks(),
        heur_lp_sub_ticks: src.heur_lp_sub_ticks(),
        node_lp_sub_ticks: src.node_lp_sub_ticks(),
        nodes_processed: src.nodes_processed(),
        lp_solves: src.lp_solves(),
        simplex_pivots: src.simplex_pivots(),
        cuts_applied: src.cuts_applied(),
        clauses_learned: src.clauses_learned(),
        tightenings: src.tightenings(),
        restarts: src.restarts(),
    };
    dst.merge_delta(&delta);
    dst.merge_lp_cost(src.lp_cost());
    dst.record_tree_progress(src.tree_progress());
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
    control: SliceControl,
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
    let heur_scheduler =
        slice_heur_scheduler(control.resumable.as_ref(), mip_policy, &input.ablation);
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

    let tree_env = tree_loop::TreeResumeEnv {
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
    let resumable = match control.resumable {
        Some(ResumableBlockState::TreeSearch(tree)) => {
            return tree_loop::resume_tree_search(
                *tree,
                tree_env,
                global_clock,
                global_metrics,
                heur_scheduler,
                heur_delta,
                observer,
            );
        }
        other => other,
    };

    let setup_env = setup::LevelSetupEnv {
        prob: &prob,
        active_level,
        mip_policy,
        execution,
        cert_pol,
        cancel,
        cached_reduced: control.cached_reduced,
    };
    #[cfg(feature = "vipr")]
    let vipr_recorder =
        vipr_bridge::init_tree_vipr_state(cert_pol, &prob, active_level, mip_policy)?;

    if resumable.is_none()
        && pure_lp::eligibility::is_pure_lp_eligible(&prob, mip_policy, &input.held_limits)
    {
        return setup::run_pure_lp_fast_path(
            input,
            setup_env,
            &mut global_clock,
            &mut global_metrics,
            heur_delta,
            observer,
        );
    }

    let root_acct = root_stage::RootStageAccounting {
        global_clock,
        global_metrics,
        heur_scheduler,
        heur_delta,
        pre_clk: clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights()),
        #[cfg(feature = "vipr")]
        vipr_recorder,
    };
    match run_node_zero(input, setup_env, resumable, &tree_env, root_acct, observer)? {
        root_stage::RootStageDispatch::Finished(done) => Ok(*done),
        root_stage::RootStageDispatch::Ready(data) => {
            tree_entry::enter_tree_search(*data, tree_env, execution, observer)
        }
    }
}

/// Heuristic scheduler of this slice: the suspended one, or a fresh one under `ablation`.
fn slice_heur_scheduler(
    resumable: Option<&ResumableBlockState>,
    mip_policy: &policy::MipPolicy,
    ablation: &ablation::AblationOverrides,
) -> heur::scheduler::HeurScheduler {
    match resumable {
        Some(ResumableBlockState::RootStage(s)) => s.prior_heur.clone(),
        Some(ResumableBlockState::ReadyForTree(s)) => s.prior_heur.clone(),
        Some(ResumableBlockState::TreeSearch(s)) => s.prior.heur.clone(),
        None => {
            let mut sched = heur::scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
            sched.set_ablation_overrides(ablation.clone());
            sched
        }
    }
}

/// Prepares the reduced formulation and runs, or resumes, its Node 0 root stage.
fn run_node_zero(
    input: SingleLevelInput,
    setup_env: setup::LevelSetupEnv<'_>,
    resumable: Option<ResumableBlockState>,
    tree_env: &tree_loop::TreeResumeEnv<'_>,
    mut acct: root_stage::RootStageAccounting,
    observer: &mut dyn search::SearchObserver,
) -> Result<root_stage::RootStageDispatch, search::SearchError> {
    let exec_env = root_stage::RootStageExecEnv {
        #[cfg(feature = "vipr")]
        prob: setup_env.prob,
        active_level: setup_env.active_level,
        mode: tree_env.mode,
        table_retention: tree_env.table_retention,
        mip_policy: setup_env.mip_policy,
        cert_pol: setup_env.cert_pol,
        execution: setup_env.execution,
        cancel: setup_env.cancel,
    };
    let prepared = match setup::build_or_reuse_level_ctx(
        input,
        setup_env,
        setup::LevelSetupAccounting {
            global_clock: &mut acct.global_clock,
            global_metrics: &mut acct.global_metrics,
            heur_scheduler: &acct.heur_scheduler,
            heur_delta: acct.heur_delta,
            pre_clk: &mut acct.pre_clk,
            #[cfg(feature = "vipr")]
            vipr_recorder: &mut acct.vipr_recorder,
            observer,
        },
    )? {
        setup::SetupOutcome::Finished(done) => {
            return Ok(root_stage::RootStageDispatch::Finished(done));
        }
        setup::SetupOutcome::Ready(ready) => *ready,
    };
    acct.heur_delta = prepared.heur_delta;

    root_stage::run_root_stage_or_resume(
        exec_env,
        root_stage::RootStageInputs {
            initial_postsolve: Arc::clone(&prepared.ctx_arc.problems.postsolve),
            ctx_arc: prepared.ctx_arc,
            input: prepared.input,
            fixings_table: prepared.fixings_table,
            carried_pseudocost_table: prepared.carried_pseudocost_table,
            carried_orig_fixings: prepared.carried_orig_fixings,
            resumable,
        },
        acct,
        observer,
    )
}

/// Seeds the coordinator with the table and pending updates an earlier slice or level carried.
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
