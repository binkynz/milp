//! Unified search-tree node execution, candidate verification, branching, conflict analysis,
//! and memory-aware node storage.
//!
//! Coordinates both epoch-barrier search workers and inline large-neighborhood search sub-MIPs
//! through a single domain-tightening, propagation, relaxation-solving, evaluation, and
//! branching pipeline (`run_node_step`), eliminating duplicate relaxation/branching logic
//! across execution backends while keeping heuristic scheduling and proof recording decoupled.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

pub mod branch;
mod branch_select;
pub mod candidate;
pub mod conflict;
pub mod learn;
pub mod probe;
pub mod pseudocost;
pub mod reduced_costs;
pub mod spawn;
pub mod state;
pub mod store;
mod store_ops;
pub mod trail;
pub mod worker;

#[cfg(test)]
mod branch_tests;
pub(crate) mod candidate_lazy;
#[cfg(test)]
mod candidate_tests;
#[cfg(test)]
mod conflict_tests;
pub(crate) mod eval;
mod explain;
#[cfg(test)]
mod state_tests;
pub(crate) mod store_keys;
#[cfg(test)]
mod store_tests;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};

use thiserror::Error;

use milp_core::model::{column, row};
use milp_core::space::{lazy, point, validity};
use milp_core::{clock, row_origin};
use milp_cuts::{cut, pool, round, scheduler};
use milp_exact::number;
use milp_lp::node::{self as lp_node, cuts as lp_cuts};
use milp_lp::{basis, propagation, solver, symmetry as lp_symmetry};

use crate::config;
use crate::metrics;
#[cfg(feature = "vipr")]
use crate::vipr;

/// Shared floating-point integrality tolerance used strictly for branching/rounding steering
/// (all exact acceptance and pruning bounds rest on integer or rational arithmetic).
pub(crate) const INTEGRALITY_EPS: f64 = 1e-6;

/// Root-depth exact activity propagation work cap in raw ops.
pub(crate) const NODE_PROP_ROOT_OPS: u64 = 65_536;
/// Shallow-depth (`depth <= 12`) exact activity propagation work cap in raw ops.
pub(crate) const NODE_PROP_SHALLOW_OPS: u64 = 4_096;
/// Deep-node exact activity propagation work cap in raw ops.
pub(crate) const NODE_PROP_DEEP_OPS: u64 = 1_024;
/// Deterministic clock weight charged per node path bound delta.
pub(crate) const NODE_PATH_OP_WEIGHT: u64 = 6;
/// Deterministic clock weight charged per spawned child node.
pub(crate) const NODE_SPAWN_OP_WEIGHT: u64 = 4;
/// Simplex pivot increment per step inside interruptible node LP chunk loops.
pub(crate) const NODE_LP_STEP_PIVOTS: u32 = 512;
/// Maximum simplex pivots permitted per node LP solve inside multi-worker epochs once an incumbent exists.
pub(crate) const PARALLEL_CHUNK_MAX_PIVOTS: u32 = 10_000;
/// Maximum simplex pivots permitted per node LP solve inside pre-incumbent multi-worker epochs.
pub(crate) const PARALLEL_CHUNK_MAX_PIVOTS_NO_INC: u32 = 2_500;
/// Multiplier applied to `epoch_slice` for parallel LP chunking and local-subtree batching.
pub(crate) const PARALLEL_SLICE_MULTIPLIER: u64 = 16;

/// Errors raised while processing a single search-tree node relaxation or separation step.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum NodeStepError {
    /// Node LP relaxation failed with an internal solver fault.
    #[error("node LP relaxation failed: {0}")]
    NodeLp(#[from] lp_node::NodeError),
    /// Cutting-plane separation failed at this node.
    #[error("tree cutting-plane round failed: {0}")]
    CutRound(#[from] cut::CutError),
    /// Certified VIPR proof recording failed.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    #[error("VIPR proof error: {0}")]
    Vipr(#[from] vipr::ViprError),
}

/// Worker topology visible during one search-tree node step.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExecutionTopology {
    SingleWorker,
    Parallel,
}

/// LP pivot chunking policy for one search-tree node step.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SliceMode {
    Whole,
    Chunked,
}

/// Whether in-tree cutting planes are permitted after a node LP solve.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TreeCutsMode {
    Off,
    On,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkBudgetOutcome {
    WithinLimit,
    Exhausted,
}

struct NodeLpStep {
    lp_outcome: lp_node::NodeOutcome,
    chunk_pivots: u32,
    budget_outcome: WorkBudgetOutcome,
}

/// Shared read-only frontier slices supplied to a node step.
#[derive(Clone, Copy)]
pub(crate) struct NodeSharedSlice<'a> {
    pub global_fixings: &'a [reduced_costs::GlobalFixing],
    pub incumbent_bound: Option<&'a number::Rational>,
    pub topology: ExecutionTopology,
    pub nodes_processed: u64,
}

/// Feature and work-budget toggles governing one node step.
#[derive(Clone, Copy)]
pub(crate) struct NodeRunLimits {
    pub slice_mode: SliceMode,
    pub tree_cuts: TreeCutsMode,
    pub effective_cut_families: u16,
    pub single_work_remaining: Option<u64>,
}

/// Immutable per-invocation node execution context.
pub(crate) struct NodeRunSpec<'a> {
    pub ctx: &'a state::LevelContext,
    pub cfg: &'a config::EngineConfig,
    pub shared: NodeSharedSlice<'a>,
    pub limits: NodeRunLimits,
}

/// Read-only pseudocost reference and mutable conflict/cut-pool tables used during a node step.
pub(crate) struct NodeSolveTables<'a> {
    pub pseudocosts: &'a pseudocost::PseudocostTable,
    pub clauses: Option<&'a mut conflict::ConflictClauseStore>,
    pub cut_pool: Option<&'a mut pool::CutPool>,
    pub cancel: Option<&'a AtomicBool>,
}

/// Relaxation solution values extracted from an optimal non-integral node LP.
pub(crate) struct FractionalLpSummary {
    pub node_lb: Option<number::Rational>,
    pub objective_approx: f64,
    pub primals_approx: Vec<f64>,
    pub lp_cutoff: Option<i64>,
}

/// Fractional LP node state handed to caller-provided heuristic/branching policy hooks while
/// `node_lp` and `trail` still hold the tightened node domain.
pub(crate) struct FractionalNodeState {
    pub lp: FractionalLpSummary,
    pub parent_basis: basis::BasisSnapshot,
    pub candidates: Vec<branch::BranchCandidate>,
}

/// Outcome returned by the caller-supplied `on_fractional` hook after branching or deferring.
pub(crate) enum FractionalResolution {
    Branched {
        children: Vec<store::NodeRecord>,
        incumbent: Option<state::IncumbentState>,
        emitted_cuts: Vec<cut::Cut>,
    },
    Paused {
        task: store::PausedTask,
        updated_node: store::NodeRecord,
        incumbent: Option<state::IncumbentState>,
        emitted_cuts: Vec<cut::Cut>,
    },
}

/// Outcome variant returned by [`run_node_step`].
pub(crate) enum NodeStepKind {
    DomainCrossed,
    Narrowed,
    ClosedInfeasible,
    ClosedCutoff,
    ClosedDominated,
    IntegralAccepted {
        children: Vec<store::NodeRecord>,
        incumbent: Option<state::IncumbentState>,
        lazy_cuts: usize,
    },
    IntegralRejected,
    LazyReenqueue {
        child: store::NodeRecord,
    },
    FallbackBranched {
        children: Vec<store::NodeRecord>,
    },
    Paused {
        task: store::PausedTask,
        updated_node: store::NodeRecord,
    },
    FractionalResolved {
        resolution: Box<FractionalResolution>,
    },
}

/// Complete result of one [`run_node_step`] execution.
pub(crate) struct NodeStepResult {
    pub kind: NodeStepKind,
    pub emitted_cuts: Vec<cut::Cut>,
    pub applied_cut_refs: Vec<row_origin::RowRef>,
    #[cfg(feature = "vipr")]
    pub vipr_leaf_hint: Option<vipr::leaf::OwnedLeafHint>,
}

/// Candidate evaluation result breakdown with separated lazy cuts and rejection reason.
pub(crate) struct CandidateCheckResult {
    pub incumbent: Option<state::IncumbentState>,
    pub lazy_rows: Vec<(lazy::Id, row::Row)>,
    pub rejection: Option<candidate::RejectionReason>,
}

/// Executes the unified search-node pipeline (`fixings` -> `deltas` -> `activity` -> `clauses`
/// -> `node_lp` -> optional `tree_cuts` -> `fathom`/`evaluate`/`on_fractional`), preserving `trail`
/// and `node_lp` undo marks on every exit path.
pub(crate) fn run_node_step<F>(
    spec: &NodeRunSpec<'_>,
    node: &mut store::NodeRecord,
    worker: &mut worker::WorkerState,
    tables: &mut NodeSolveTables<'_>,
    on_fractional: F,
) -> Result<NodeStepResult, NodeStepError>
where
    F: FnOnce(
        &mut worker::WorkerState,
        &NodeRunSpec<'_>,
        &store::NodeRecord,
        FractionalNodeState,
        &mut NodeSolveTables<'_>,
    ) -> Result<FractionalResolution, NodeStepError>,
{
    let lp_mark = worker.relaxation.node_lp.mark();
    let trail_mark = worker.relaxation.trail.mark();
    worker
        .relaxation
        .node_lp
        .set_lineage(node.tree.lineage.clone());

    let epoch_start_raw = worker.runtime.clock.spent_raw();
    let result = run_node_step_inner(spec, node, worker, tables, epoch_start_raw, on_fractional);

    worker.relaxation.trail.undo(trail_mark);
    let _ = worker.relaxation.node_lp.undo(lp_mark);

    result
}

fn run_node_step_inner<F>(
    spec: &NodeRunSpec<'_>,
    node: &mut store::NodeRecord,
    worker: &mut worker::WorkerState,
    tables: &mut NodeSolveTables<'_>,
    epoch_start_raw: u64,
    on_fractional: F,
) -> Result<NodeStepResult, NodeStepError>
where
    F: FnOnce(
        &mut worker::WorkerState,
        &NodeRunSpec<'_>,
        &store::NodeRecord,
        FractionalNodeState,
        &mut NodeSolveTables<'_>,
    ) -> Result<FractionalResolution, NodeStepError>,
{
    let kind = match tighten_node_domain(spec, node, worker, tables) {
        TightenDomainOutcome::Open => None,
        TightenDomainOutcome::DomainCrossed => Some(NodeStepKind::DomainCrossed),
        TightenDomainOutcome::Narrowed => Some(NodeStepKind::Narrowed),
    };
    if let Some(leaf_kind) = kind {
        worker.pending.metrics.tree.processed =
            worker.pending.metrics.tree.processed.saturating_add(1);
        worker.pending.metrics.tree.pruned = worker.pending.metrics.tree.pruned.saturating_add(1);
        return Ok(NodeStepResult {
            kind: leaf_kind,
            emitted_cuts: Vec::new(),
            applied_cut_refs: Vec::new(),
            #[cfg(feature = "vipr")]
            vipr_leaf_hint: None,
        });
    }

    if let Some(snap) = &node.payload.basis {
        let _ = worker.relaxation.node_lp.load_basis_or_adapt(snap);
    }

    let lp_cutoff = spec
        .shared
        .incumbent_bound
        .and_then(|inc| spec.ctx.objective.cutoff_config.safe_lp_cutoff(inc));
    let lp_before_solve = worker.pending.metrics.work.node_lp_raw;
    let NodeLpStep {
        mut lp_outcome,
        chunk_pivots,
        budget_outcome,
    } = solve_node_lp_relaxation(spec, worker, tables.cancel, epoch_start_raw, lp_cutoff)?;
    let _node_lp_spent = worker
        .pending
        .metrics
        .work
        .node_lp_raw
        .saturating_sub(lp_before_solve);

    let mut emitted_cuts = Vec::new();
    let mut applied_cut_refs = Vec::new();
    let cut_sched = &spec.cfg.relaxation.cuts.schedule;
    let max_node_rounds = cut_sched.node_rounds.get();
    let shallow_cap = match spec.shared.topology {
        ExecutionTopology::SingleWorker => cut_sched.node_shallow_depth.get(),
        ExecutionTopology::Parallel => cut_sched.node_parallel_shallow_depth.get(),
    };
    let shallow_ok = shallow_cap > 0 && node.tree.depth <= shallow_cap;
    let mut basis_polished = false;
    let slice_elapsed = worker
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(epoch_start_raw);
    let slice_cap = match spec.shared.topology {
        ExecutionTopology::SingleWorker => spec.cfg.control.work.slice.epoch_slice.get(),
        ExecutionTopology::Parallel => effective_lp_slice_cap(spec),
    };
    let within_slice =
        spec.limits.slice_mode == SliceMode::Whole || slice_elapsed < slice_cap || shallow_ok;
    let tree_cuts_eligible = spec.limits.tree_cuts == TreeCutsMode::On
        && budget_outcome == WorkBudgetOutcome::WithinLimit
        && max_node_rounds > 0
        && spec.cfg.relaxation.cuts.policy.enabled.is_on()
        && !spec.cfg.runtime.certified.is_on()
        && within_slice
        && tables.cut_pool.is_some();
    if tree_cuts_eligible
        && let lp_node::NodeOutcome::Optimal {
            ref mut safe_bound, ..
        } = lp_outcome
    {
        let mut init_lb = safe_bound
            .as_ref()
            .map(|b| spec.ctx.objective.cutoff_config.bound_from_safe(b))
            .max(node.bound.lower.clone());
        if !eval::is_bound_dominated(
            &spec.ctx.problems.problem,
            spec.ctx.objective.cutoff_config.position,
            init_lb.as_ref(),
            spec.shared.incumbent_bound,
        ) {
            polish_worker_dual_bound(
                spec,
                worker,
                spec.shared.incumbent_bound,
                Some(safe_bound),
                &mut init_lb,
                tables.cancel,
            );
            basis_polished = true;
        }
    }
    if tree_cuts_eligible
        && let lp_node::NodeOutcome::Optimal {
            safe_bound: ref init_sb,
            ..
        } = lp_outcome
    {
        let init_lb = init_sb
            .as_ref()
            .map(|b| spec.ctx.objective.cutoff_config.bound_from_safe(b))
            .max(node.bound.lower.clone());
        if !eval::is_bound_dominated(
            &spec.ctx.problems.problem,
            spec.ctx.objective.cutoff_config.position,
            init_lb.as_ref(),
            spec.shared.incumbent_bound,
        ) && let Some(pool) = tables.cut_pool.as_deref_mut()
        {
            worker
                .policies
                .cut_scheduler
                .enter_node(scheduler::ContextMode::TreeNode);
            let round_driver = round::CutRound::new();
            let mut prev_round_lb = init_lb;

            for round_idx in 0..max_node_rounds {
                if round_idx > 0 {
                    let lp_node::NodeOutcome::Optimal {
                        safe_bound: ref cur_sb,
                        ..
                    } = lp_outcome
                    else {
                        break;
                    };
                    prev_round_lb = cur_sb
                        .as_ref()
                        .map(|b| spec.ctx.objective.cutoff_config.bound_from_safe(b))
                        .max(prev_round_lb);
                    if tables
                        .cancel
                        .is_some_and(|cancel| cancel.load(Ordering::Relaxed))
                        || worker.policies.cut_scheduler.should_stop_node()
                        || eval::is_bound_dominated(
                            &spec.ctx.problems.problem,
                            spec.ctx.objective.cutoff_config.position,
                            prev_round_lb.as_ref(),
                            spec.shared.incumbent_bound,
                        )
                    {
                        break;
                    }
                }

                let lp_primals_before_cuts = worker
                    .relaxation
                    .node_lp
                    .iterate()
                    .map(|it| it.col_values());
                let cut_settings = spec
                    .cfg
                    .relaxation
                    .cuts
                    .to_cut_settings_with_families(spec.limits.effective_cut_families);
                let cut_before = worker.runtime.clock.spent_raw();
                let round_req = round::RoundRequest::new(
                    spec.ctx.objective.active_level,
                    eval::node_validity(spec.ctx, node),
                    &spec.ctx.problems.structure,
                    cut_settings,
                )
                .with_base_cache(Some(&spec.ctx.problems.base_cache))
                .with_cancel(tables.cancel);
                let round_out = round_driver.run(
                    &mut worker.relaxation.node_lp,
                    pool,
                    &mut worker.policies.cut_scheduler,
                    &mut worker.runtime.clock,
                    round_req,
                )?;
                let cut_spent = worker.runtime.clock.spent_raw().saturating_sub(cut_before);
                worker
                    .pending
                    .metrics
                    .record_phase(metrics::Phase::TreeCuts, cut_spent);
                worker.pending.metrics.cuts.generated = worker
                    .pending
                    .metrics
                    .cuts
                    .generated
                    .saturating_add(round_out.stats.total_generated());
                worker.pending.metrics.cuts.applied = worker
                    .pending
                    .metrics
                    .cuts
                    .applied
                    .saturating_add(round_out.stats.total_applied());
                let mut round_applied_refs = round_out.applied_refs.clone();
                for rref in &round_out.applied_refs {
                    applied_cut_refs.push(*rref);
                    if let Some(pref) = rref.pool()
                        && !pool.is_inherited_slot(pref)
                        && let Some(rec) = pool.get(pref)
                        && rec.cut().validity().region() == validity::Region::Global
                    {
                        emitted_cuts.push(rec.cut().clone());
                    }
                }
                if candidate::CandidateEvaluator::has_fractional_families(
                    &spec.ctx.problems.original_problem,
                ) && round_out.stop == round::RoundStop::Completed
                    && !tables
                        .cancel
                        .is_some_and(|cancel| cancel.load(Ordering::Relaxed))
                    && let Some(primals) = lp_primals_before_cuts
                {
                    let relaxed_orig = spec
                        .ctx
                        .problems
                        .postsolve
                        .uncrush_relaxed(point::Relaxed::new(primals));
                    let lazy_before = worker.runtime.clock.spent_raw();
                    let lazy_rows = candidate::CandidateEvaluator::separate_fractional(
                        &spec.ctx.problems.original_problem,
                        &relaxed_orig,
                        &mut worker.runtime.clock,
                    );
                    let lazy_spent = worker.runtime.clock.spent_raw().saturating_sub(lazy_before);
                    worker
                        .pending
                        .metrics
                        .record_phase(metrics::Phase::TreeCuts, lazy_spent);
                    match eval::apply_lazy_rows_to_lp(
                        &lazy_rows,
                        spec.ctx,
                        &worker.relaxation.trail,
                        pool,
                        &mut worker.relaxation.node_lp,
                        u64::from(round_idx),
                    )? {
                        eval::LazyCutApplyOutcome::ProvedInfeasible => {
                            worker.pending.metrics.tree.processed =
                                worker.pending.metrics.tree.processed.saturating_add(1);
                            worker.pending.metrics.tree.pruned =
                                worker.pending.metrics.tree.pruned.saturating_add(1);
                            return Ok(NodeStepResult {
                                kind: NodeStepKind::ClosedInfeasible,
                                emitted_cuts,
                                applied_cut_refs,
                                #[cfg(feature = "vipr")]
                                vipr_leaf_hint: None,
                            });
                        }
                        eval::LazyCutApplyOutcome::Applied {
                            applied_refs: lazy_refs,
                            newly_minted_cuts,
                            generated_count,
                        } => {
                            worker.pending.metrics.cuts.generated = worker
                                .pending
                                .metrics
                                .cuts
                                .generated
                                .saturating_add(generated_count);
                            let applied_u64 = u64::try_from(lazy_refs.len()).unwrap_or(u64::MAX);
                            worker.pending.metrics.cuts.applied = worker
                                .pending
                                .metrics
                                .cuts
                                .applied
                                .saturating_add(applied_u64);
                            applied_cut_refs.extend(lazy_refs.iter().copied());
                            round_applied_refs.extend(lazy_refs);
                            emitted_cuts.extend(newly_minted_cuts);
                        }
                    }
                }
                if round_applied_refs.is_empty() {
                    let summary = eval::build_round_outcome_summary(
                        0,
                        prev_round_lb.as_ref(),
                        prev_round_lb.as_ref(),
                        spec.shared.incumbent_bound,
                        &spec.ctx.objective.cutoff_config,
                    );
                    worker.policies.cut_scheduler.finish_round(summary);
                    break;
                }

                let mut re_req = lp_node::NodeSolveRequest::default();
                re_req.pivot_limit = solver::PivotLimit::new(chunk_pivots);
                re_req.cutoff = lp_cutoff;
                re_req.bound_policy = lp_node::BoundEvaluationPolicy::Direct;
                let lp_re_before = worker.runtime.clock.spent_raw();
                lp_outcome = worker.relaxation.node_lp.solve_with_cancel(
                    re_req,
                    &mut worker.runtime.clock,
                    tables.cancel,
                )?;
                let lp_re_spent = worker
                    .runtime
                    .clock
                    .spent_raw()
                    .saturating_sub(lp_re_before);
                worker.pending.metrics.record_node_lp(lp_re_spent);
                basis_polished = false;

                match lp_outcome {
                    lp_node::NodeOutcome::Optimal {
                        ref mut safe_bound, ..
                    } => {
                        let mut next_lb = safe_bound
                            .as_ref()
                            .map(|b| spec.ctx.objective.cutoff_config.bound_from_safe(b))
                            .max(prev_round_lb.clone());
                        polish_worker_dual_bound(
                            spec,
                            worker,
                            spec.shared.incumbent_bound,
                            Some(safe_bound),
                            &mut next_lb,
                            tables.cancel,
                        );
                        basis_polished = true;
                        let summary = eval::build_round_outcome_summary(
                            lp_re_spent,
                            prev_round_lb.as_ref(),
                            next_lb.as_ref(),
                            spec.shared.incumbent_bound,
                            &spec.ctx.objective.cutoff_config,
                        );
                        let deactivated = round_driver.settle_post_resolve(
                            &mut worker.relaxation.node_lp,
                            pool,
                            &mut worker.policies.cut_scheduler,
                            &round_applied_refs,
                            cut_settings.purge,
                            summary,
                        )?;
                        if deactivated > 0 {
                            let mut settle_req = lp_node::NodeSolveRequest::default();
                            settle_req.pivot_limit = solver::PivotLimit::new(chunk_pivots);
                            settle_req.cutoff = lp_cutoff;
                            settle_req.bound_policy = lp_node::BoundEvaluationPolicy::Direct;
                            let settle_lp_before = worker.runtime.clock.spent_raw();
                            lp_outcome = worker.relaxation.node_lp.solve_with_cancel(
                                settle_req,
                                &mut worker.runtime.clock,
                                tables.cancel,
                            )?;
                            let settle_lp_spent = worker
                                .runtime
                                .clock
                                .spent_raw()
                                .saturating_sub(settle_lp_before);
                            worker.pending.metrics.record_node_lp(settle_lp_spent);
                            basis_polished = false;
                        }
                        prev_round_lb = next_lb;
                    }
                    lp_node::NodeOutcome::Infeasible { .. }
                    | lp_node::NodeOutcome::Cutoff { .. } => {
                        let summary = eval::fathom_round_outcome_summary(
                            lp_re_spent,
                            prev_round_lb.as_ref(),
                            spec.shared.incumbent_bound,
                        );
                        worker.policies.cut_scheduler.finish_round(summary);
                        break;
                    }
                    _ => {
                        let summary = eval::build_round_outcome_summary(
                            lp_re_spent,
                            prev_round_lb.as_ref(),
                            prev_round_lb.as_ref(),
                            spec.shared.incumbent_bound,
                            &spec.ctx.objective.cutoff_config,
                        );
                        worker.policies.cut_scheduler.finish_round(summary);
                        break;
                    }
                }
            }
        }
    }

    #[cfg(feature = "vipr")]
    let mut vipr_leaf_hint: Option<vipr::leaf::OwnedLeafHint> = None;
    let kind = match lp_outcome {
        lp_node::NodeOutcome::Infeasible { farkas } => {
            if spec.cfg.search.conflict.switches.proofs.is_on() {
                let has_cut_mult = farkas.multipliers.iter().any(|(origin, mult)| {
                    !mult.is_zero() && matches!(origin, lp_cuts::NodeRowOrigin::Cut(_))
                });
                let active_cuts = if has_cut_mult {
                    worker.relaxation.node_lp.active_cuts_list()
                } else {
                    Vec::new()
                };
                if let Some((row, cols)) = learn::ConflictAnalyzer::analyze_farkas_with_cuts(
                    &farkas,
                    &spec.ctx.problems.problem,
                    spec.ctx.objective.active_level,
                    &node.tree.lineage,
                    usize::try_from(spec.cfg.search.conflict.limits.support_cap.get())
                        .unwrap_or(256),
                    &active_cuts,
                ) {
                    if !cols.is_empty() {
                        worker
                            .pending
                            .pseudocosts
                            .conflict_bumps
                            .extend(cols.into_iter().map(|c| (c, 1.0)));
                        worker.pending.metrics.cuts.conflicts_learned = worker
                            .pending
                            .metrics
                            .cuts
                            .conflicts_learned
                            .saturating_add(1);
                    }
                    let max_clause_len = usize::try_from(
                        spec.cfg.search.conflict.limits.max_learned_clause_len.get(),
                    )
                    .unwrap_or(0)
                    .min(
                        usize::try_from(spec.cfg.search.conflict.limits.max_width.get())
                            .unwrap_or(0),
                    );
                    if !spec.cfg.runtime.certified.is_on()
                        && spec.cfg.search.conflict.switches.clauses.is_on()
                        && max_clause_len > 0
                        && let Some(clause_rec) =
                            learn::ConflictAnalyzer::farkas_row_to_clause_with_trail(
                                &row,
                                &spec.ctx.problems.problem,
                                &worker.relaxation.trail,
                                max_clause_len,
                            )
                    {
                        worker.pending.learned_clauses.push(clause_rec);
                    }
                }
            }
            #[cfg(feature = "vipr")]
            {
                vipr_leaf_hint = extract_farkas_leaf_hint(spec.cfg.runtime.certified, &farkas);
            }
            worker.pending.metrics.tree.processed =
                worker.pending.metrics.tree.processed.saturating_add(1);
            worker.pending.metrics.tree.pruned =
                worker.pending.metrics.tree.pruned.saturating_add(1);
            NodeStepKind::ClosedInfeasible
        }
        lp_node::NodeOutcome::Cutoff { .. } => {
            #[cfg(feature = "vipr")]
            {
                vipr_leaf_hint = extract_lp_basis_leaf_hint(
                    spec.cfg.runtime.certified,
                    &mut worker.relaxation.node_lp,
                );
            }
            worker.pending.metrics.tree.processed =
                worker.pending.metrics.tree.processed.saturating_add(1);
            worker.pending.metrics.tree.pruned =
                worker.pending.metrics.tree.pruned.saturating_add(1);
            NodeStepKind::ClosedCutoff
        }
        lp_node::NodeOutcome::Unsolved {
            cause, safe_bound, ..
        } => handle_unsolved_node(
            spec,
            node,
            worker,
            tables.cancel,
            UnsolvedNodeStatus {
                epoch_start_raw,
                budget_outcome,
                chunk_pivots,
                cause,
                safe_bound,
            },
            &mut emitted_cuts,
        ),
        lp_node::NodeOutcome::Optimal {
            objective_approx,
            mut safe_bound,
            primals_approx,
            ..
        } => {
            let mut node_lb = safe_bound
                .as_ref()
                .map(|b| spec.ctx.objective.cutoff_config.bound_from_safe(b))
                .max(node.bound.lower.clone());
            if !basis_polished {
                polish_worker_dual_bound(
                    spec,
                    worker,
                    spec.shared.incumbent_bound,
                    Some(&mut safe_bound),
                    &mut node_lb,
                    tables.cancel,
                );
            }
            let _ = &safe_bound;

            let dominated = eval::is_bound_dominated(
                &spec.ctx.problems.problem,
                spec.ctx.objective.cutoff_config.position,
                node_lb.as_ref(),
                spec.shared.incumbent_bound,
            );

            if dominated {
                #[cfg(feature = "vipr")]
                {
                    vipr_leaf_hint = extract_lp_basis_leaf_hint(
                        spec.cfg.runtime.certified,
                        &mut worker.relaxation.node_lp,
                    );
                }
                worker.pending.metrics.tree.processed =
                    worker.pending.metrics.tree.processed.saturating_add(1);
                worker.pending.metrics.tree.pruned =
                    worker.pending.metrics.tree.pruned.saturating_add(1);
                NodeStepKind::ClosedDominated
            } else {
                let cands_opt = worker.relaxation.node_lp.iterate().map(|iter| {
                    let frac_ppm = eval::compute_fractionality_ppm(
                        &spec.ctx.problems.problem,
                        &primals_approx,
                    );
                    worker.pending.metrics.record_fractionality_ppm(frac_ppm);
                    worker.policies.branch_scheduler.collect_candidates(
                        &spec.ctx.problems.problem,
                        &iter,
                        &worker.relaxation.trail,
                    )
                });

                if let Some(cands) = cands_opt {
                    if cands.is_empty() {
                        let step_kind = evaluate_integral_node(
                            spec,
                            node,
                            worker,
                            tables.cancel,
                            node_lb.as_ref(),
                            &primals_approx,
                            &mut emitted_cuts,
                        );
                        #[cfg(feature = "vipr")]
                        if closes_as_optimal_leaf(&step_kind) {
                            vipr_leaf_hint = extract_lp_basis_leaf_hint(
                                spec.cfg.runtime.certified,
                                &mut worker.relaxation.node_lp,
                            );
                        }
                        step_kind
                    } else {
                        let parent_basis = worker
                            .relaxation
                            .node_lp
                            .save_basis(basis::WeightRetention::Keep);
                        let frac_state = FractionalNodeState {
                            lp: FractionalLpSummary {
                                node_lb: node_lb.clone(),
                                objective_approx,
                                primals_approx,
                                lp_cutoff,
                            },
                            parent_basis,
                            candidates: cands,
                        };
                        let resolution = on_fractional(worker, spec, node, frac_state, tables)?;
                        let extra = match resolution {
                            FractionalResolution::Branched {
                                ref emitted_cuts, ..
                            }
                            | FractionalResolution::Paused {
                                ref emitted_cuts, ..
                            } => emitted_cuts.as_slice(),
                        };
                        emitted_cuts.extend(extra.iter().cloned());
                        NodeStepKind::FractionalResolved {
                            resolution: Box::new(resolution),
                        }
                    }
                } else {
                    eval::fallback_or_pause_node(
                        spec,
                        node,
                        worker,
                        tables.cancel,
                        node_lb,
                        &mut emitted_cuts,
                    )
                }
            }
        }
        _ => eval::fallback_or_pause_node(
            spec,
            node,
            worker,
            tables.cancel,
            node.bound.lower.clone(),
            &mut emitted_cuts,
        ),
    };

    Ok(NodeStepResult {
        kind,
        emitted_cuts,
        applied_cut_refs,
        #[cfg(feature = "vipr")]
        vipr_leaf_hint,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TightenDomainOutcome {
    Open,
    DomainCrossed,
    Narrowed,
}

fn tighten_node_domain(
    spec: &NodeRunSpec<'_>,
    node: &store::NodeRecord,
    worker: &mut worker::WorkerState,
    tables: &mut NodeSolveTables<'_>,
) -> TightenDomainOutcome {
    for fixing in spec.shared.global_fixings {
        if !fixing
            .validity
            .reach()
            .holds_at(spec.ctx.objective.active_level)
            || fixing.validity.region() != validity::Region::Global
        {
            continue;
        }
        if worker.relaxation.trail.tighten(
            fixing.column,
            fixing.side,
            fixing.value,
            0,
            trail::TrailReason::GlobalFixing,
            spec.ctx.objective.base_validity,
        ) == trail::TightenOutcome::Empty
            || matches!(
                worker
                    .relaxation
                    .node_lp
                    .tighten(fixing.column, fixing.side, fixing.value),
                Ok(solver::Tightened::Empty)
            )
        {
            return TightenDomainOutcome::DomainCrossed;
        }
    }

    let mut prev_depth = 0_u32;
    for (idx, delta) in node.payload.deltas.iter().enumerate() {
        let delta_depth = delta.resolved_depth(idx, prev_depth, node.tree.depth);
        prev_depth = delta_depth;
        if worker.relaxation.trail.tighten(
            delta.column,
            delta.side,
            delta.value,
            delta_depth,
            trail::TrailReason::Branch,
            spec.ctx.objective.base_validity,
        ) == trail::TightenOutcome::Empty
            || matches!(
                worker
                    .relaxation
                    .node_lp
                    .tighten(delta.column, delta.side, delta.value),
                Ok(solver::Tightened::Empty)
            )
        {
            return TightenDomainOutcome::DomainCrossed;
        }
    }

    let prop_ops = if node.tree.depth == 0 {
        NODE_PROP_ROOT_OPS
    } else if node.tree.depth <= 12 {
        NODE_PROP_SHALLOW_OPS
    } else {
        NODE_PROP_DEEP_OPS
    };
    if !spec.cfg.runtime.certified.is_on()
        && worker.propagate_activity_deltas(
            spec.ctx,
            spec.shared.global_fixings,
            &node.payload.deltas,
            prop_ops,
            node.tree.depth,
        ) == propagation::activity::PropagationVerdict::Empty
    {
        return TightenDomainOutcome::DomainCrossed;
    }

    if let Some(early) = run_node_symmetry_propagation(spec, node, worker, prop_ops) {
        return early;
    }

    if spec.cfg.search.conflict.switches.clauses.is_on()
        && let Some(clauses) = tables.clauses.as_deref_mut()
    {
        let before_clause_len = worker.relaxation.trail.entries().len();
        match clauses.propagate(
            &mut worker.relaxation.trail,
            spec.ctx.objective.active_level,
            Some(&node.tree.lineage),
            node.tree.depth,
            spec.cfg.search.conflict.work.sweep_cap.get(),
        ) {
            conflict::ClausePropagationOutcome::Conflict { clause, .. } => {
                let conflict_depth = clauses.clause_conflict_depth(
                    clause,
                    &worker.relaxation.trail,
                    node.tree.depth,
                );
                let res = learn::ConflictAnalyzer::resolve_1uip_in(
                    learn::ResolutionContext::new(
                        &spec.ctx.problems.problem,
                        &worker.relaxation.trail,
                        Some(&spec.ctx.problems.structure),
                    ),
                    learn::ConflictSeed::Clause(clause),
                    conflict_depth,
                    spec.ctx.objective.active_level,
                    clauses,
                    &BTreeSet::new(),
                );
                if !res.learned_columns.is_empty() {
                    for col in res.learned_columns {
                        worker.pending.pseudocosts.conflict_bumps.push((col, 1.0));
                    }
                    worker.pending.metrics.cuts.conflicts_learned = worker
                        .pending
                        .metrics
                        .cuts
                        .conflicts_learned
                        .saturating_add(1);
                }
                return TightenDomainOutcome::DomainCrossed;
            }
            conflict::ClausePropagationOutcome::Holds { tightened, .. } if tightened > 0 => {
                if let Some(new_entries) =
                    worker.relaxation.trail.entries().get(before_clause_len..)
                {
                    for entry in new_entries {
                        if matches!(
                            worker.relaxation.node_lp.tighten(
                                entry.column,
                                entry.side,
                                entry.new_value,
                            ),
                            Ok(solver::Tightened::Empty)
                        ) {
                            return TightenDomainOutcome::DomainCrossed;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    TightenDomainOutcome::Open
}

fn run_node_symmetry_propagation(
    spec: &NodeRunSpec<'_>,
    node: &store::NodeRecord,
    worker: &mut worker::WorkerState,
    prop_ops: u64,
) -> Option<TightenDomainOutcome> {
    if spec.cfg.runtime.certified.is_on() || !spec.cfg.search.symmetry.enabled.is_on() {
        return None;
    }
    let sym_model = spec.ctx.symmetry.as_deref()?;
    if sym_model.is_empty() || !eval::prepare_symmetry_inputs(sym_model, spec, node, worker) {
        return None;
    }

    let sym_work_cap = if node.tree.depth == 0 {
        NODE_PROP_ROOT_OPS
    } else {
        prop_ops
    };
    let (outcome, sym_ops) = {
        let scratch = &mut worker.relaxation.symmetry_scratch;
        let sym_ctx = lp_symmetry::PropagationContext::new(
            node.tree.depth,
            &scratch.branch_deltas,
            &scratch.active_fixings,
            &scratch.extra_stabilized,
        )
        .with_dirty_components(Some(&scratch.dirty_components))
        .with_work_cap(sym_work_cap);

        lp_symmetry::propagate_symmetry_with_statuses(
            sym_model,
            &mut scratch.bounds,
            &sym_ctx,
            &mut scratch.component_statuses,
        )
    };
    eval::update_symmetry_backoff(
        sym_model,
        &spec.cfg.search.symmetry.orbital_backoff,
        &mut worker.relaxation.symmetry_scratch,
    );
    if sym_ops > 0 {
        let sym_before = worker.runtime.clock.spent_raw();
        worker
            .runtime
            .clock
            .record(clock::CounterFamily::Propagation, sym_ops);
        let sym_spent = worker.runtime.clock.spent_raw().saturating_sub(sym_before);
        worker
            .pending
            .metrics
            .record_phase(metrics::Phase::PropagationConflict, sym_spent);
    }

    match outcome {
        lp_symmetry::SymmetryOutcome::Unchanged => None,
        lp_symmetry::SymmetryOutcome::Pruned => Some(TightenDomainOutcome::Narrowed),
        lp_symmetry::SymmetryOutcome::Narrowed(tightenings) => {
            let mut any_applied = false;
            for t in tightenings {
                let reason = match t.reason {
                    lp_symmetry::PropagateReason::Order => trail::TrailReason::Order,
                    lp_symmetry::PropagateReason::Symmetry => trail::TrailReason::Symmetry,
                    _ => trail::TrailReason::Symmetry,
                };
                match worker.relaxation.trail.tighten(
                    t.column,
                    t.side,
                    t.value,
                    node.tree.depth,
                    reason,
                    spec.ctx.objective.base_validity,
                ) {
                    trail::TightenOutcome::Empty => return Some(TightenDomainOutcome::Narrowed),
                    trail::TightenOutcome::Tightened => {
                        any_applied = true;
                        if matches!(
                            worker.relaxation.node_lp.tighten(t.column, t.side, t.value),
                            Ok(solver::Tightened::Empty)
                        ) {
                            return Some(TightenDomainOutcome::Narrowed);
                        }
                    }
                    trail::TightenOutcome::Unchanged => {}
                }
            }

            if any_applied {
                // Re-sweep affected row activity after symmetry narrows any column bounds.
                let mut extra_bounds =
                    std::mem::take(&mut worker.relaxation.symmetry_scratch.extra_activity_bounds);
                extra_bounds.clear();
                extra_bounds.extend(
                    worker
                        .relaxation
                        .trail
                        .entries()
                        .iter()
                        .filter(|e| {
                            !matches!(
                                e.reason,
                                trail::TrailReason::Root
                                    | trail::TrailReason::GlobalFixing
                                    | trail::TrailReason::Branch
                            )
                        })
                        .map(|e| (e.column, e.side, e.new_value)),
                );
                let verdict = worker.propagate_activity_with_extra(
                    spec.ctx,
                    spec.shared.global_fixings,
                    &node.payload.deltas,
                    &extra_bounds,
                    prop_ops,
                    node.tree.depth,
                );
                worker.relaxation.symmetry_scratch.extra_activity_bounds = extra_bounds;
                if verdict == propagation::activity::PropagationVerdict::Empty {
                    return Some(if node.tree.depth >= 1 {
                        TightenDomainOutcome::Narrowed
                    } else {
                        TightenDomainOutcome::DomainCrossed
                    });
                }
            }

            None
        }
        _ => None,
    }
}

fn solve_node_lp_relaxation(
    spec: &NodeRunSpec<'_>,
    worker: &mut worker::WorkerState,
    cancel: Option<&AtomicBool>,
    epoch_start_raw: u64,
    lp_cutoff: Option<i64>,
) -> Result<NodeLpStep, NodeStepError> {
    let max_pivots = spec.cfg.relaxation.lp.pivots.max_node_pivots.get();
    let chunk_pivots = if spec.shared.topology == ExecutionTopology::Parallel {
        let cap = if spec.shared.incumbent_bound.is_some() {
            PARALLEL_CHUNK_MAX_PIVOTS
        } else {
            PARALLEL_CHUNK_MAX_PIVOTS_NO_INC
        };
        max_pivots.min(cap)
    } else {
        max_pivots
    };

    if spec.limits.slice_mode == SliceMode::Whole {
        let mut req = lp_node::NodeSolveRequest::default();
        req.pivot_limit = solver::PivotLimit::new(chunk_pivots);
        req.cutoff = lp_cutoff;
        req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
        let lp_before = worker.runtime.clock.spent_raw();
        let out =
            worker
                .relaxation
                .node_lp
                .solve_with_cancel(req, &mut worker.runtime.clock, cancel)?;
        let lp_spent = worker.runtime.clock.spent_raw().saturating_sub(lp_before);
        worker.pending.metrics.record_node_lp(lp_spent);
        return Ok(NodeLpStep {
            lp_outcome: out,
            chunk_pivots,
            budget_outcome: WorkBudgetOutcome::WithinLimit,
        });
    }

    let slice_cap = effective_lp_slice_cap(spec);
    let mut pivots_rem = chunk_pivots;
    let mut budget_outcome = WorkBudgetOutcome::WithinLimit;
    let mut bound_tracker = eval::ChunkBoundTracker::default();
    let mut corrector_throttle = eval::CorrectorThrottle::new();
    let lp_before = worker.runtime.clock.spent_raw();
    let lp_outcome = loop {
        let step_pivots = pivots_rem.clamp(1, NODE_LP_STEP_PIVOTS);
        let final_chunk = eval::FinalChunk::from_last(pivots_rem <= step_pivots);
        let bound_policy = corrector_throttle.policy_for_chunk(final_chunk);
        let mut req = lp_node::NodeSolveRequest::default();
        req.pivot_limit = solver::PivotLimit::new(step_pivots);
        req.cutoff = lp_cutoff;
        req.bound_policy = bound_policy;
        let mark = eval::CorrectorThrottle::snapshot_clock(&worker.runtime.clock);
        let step_out =
            worker
                .relaxation
                .node_lp
                .solve_with_cancel(req, &mut worker.runtime.clock, cancel)?;
        corrector_throttle.finish_chunk(bound_policy, &step_out, mark, &worker.runtime.clock);
        bound_tracker.record(&step_out);
        pivots_rem = pivots_rem.saturating_sub(step_pivots);
        let elapsed_slice = worker
            .runtime
            .clock
            .spent_raw()
            .saturating_sub(epoch_start_raw);
        if spec.shared.topology == ExecutionTopology::SingleWorker
            && spec
                .limits
                .single_work_remaining
                .is_some_and(|rem| worker.runtime.clock.unflushed_raw() >= rem)
        {
            budget_outcome = WorkBudgetOutcome::Exhausted;
        }
        let stop_chunk = !matches!(
            step_out,
            lp_node::NodeOutcome::Unsolved {
                cause: lp_node::NodeUnsolvedCause::Budget,
                ..
            }
        ) || pivots_rem == 0
            || budget_outcome == WorkBudgetOutcome::Exhausted
            || cancel.is_some_and(|c| c.load(Ordering::Acquire))
            || (spec.shared.topology == ExecutionTopology::Parallel && elapsed_slice >= slice_cap);
        if stop_chunk {
            break bound_tracker.finalize(step_out, eval::ReducedCostBoundPairing::MonotonicAll);
        }
    };
    let lp_spent = worker.runtime.clock.spent_raw().saturating_sub(lp_before);
    worker.pending.metrics.record_node_lp(lp_spent);

    Ok(NodeLpStep {
        lp_outcome,
        chunk_pivots,
        budget_outcome,
    })
}

fn effective_lp_slice_cap(spec: &NodeRunSpec<'_>) -> u64 {
    let base = spec.cfg.control.work.slice.epoch_slice.get();
    match spec.shared.topology {
        ExecutionTopology::Parallel if spec.shared.incumbent_bound.is_some() => {
            base.saturating_mul(PARALLEL_SLICE_MULTIPLIER)
        }
        ExecutionTopology::Parallel | ExecutionTopology::SingleWorker => base,
    }
}

struct UnsolvedNodeStatus {
    epoch_start_raw: u64,
    budget_outcome: WorkBudgetOutcome,
    chunk_pivots: u32,
    cause: lp_node::NodeUnsolvedCause,
    safe_bound: Option<number::Rational>,
}

fn handle_unsolved_node(
    spec: &NodeRunSpec<'_>,
    node: &mut store::NodeRecord,
    worker: &mut worker::WorkerState,
    cancel: Option<&AtomicBool>,
    status: UnsolvedNodeStatus,
    emitted_cuts: &mut Vec<cut::Cut>,
) -> NodeStepKind {
    let lb = status
        .safe_bound
        .map(|b| spec.ctx.objective.cutoff_config.bound_from_safe(&b))
        .max(node.bound.lower.clone());
    let slice_cap = effective_lp_slice_cap(spec);
    let elapsed_slice = worker
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(status.epoch_start_raw);
    let should_pause = status.budget_outcome == WorkBudgetOutcome::Exhausted
        || status.cause == lp_node::NodeUnsolvedCause::Cancelled
        || (spec.limits.slice_mode == SliceMode::Chunked
            && status.cause == lp_node::NodeUnsolvedCause::Budget
            && (elapsed_slice >= slice_cap
                || status.chunk_pivots < spec.cfg.relaxation.lp.pivots.max_node_pivots.get()));
    if should_pause {
        node.bound.lower = lb.clone();
        node.payload.basis = Some(
            worker
                .relaxation
                .node_lp
                .save_basis(basis::WeightRetention::Keep),
        );
        return NodeStepKind::Paused {
            task: store::PausedTask::new(
                worker.runtime.worker_id,
                node.id,
                lb,
                node.tree.depth,
                node.tree.generation,
                store::PausedTaskKind::NodeLp,
            ),
            updated_node: node.clone(),
        };
    }

    eval::fallback_or_pause_node(spec, node, worker, cancel, lb, emitted_cuts)
}

fn evaluate_integral_node(
    spec: &NodeRunSpec<'_>,
    node: &store::NodeRecord,
    worker: &mut worker::WorkerState,
    cancel: Option<&AtomicBool>,
    node_lb: Option<&number::Rational>,
    primals_approx: &[f64],
    emitted_cuts: &mut Vec<cut::Cut>,
) -> NodeStepKind {
    let int_vals: Vec<i64> = spec
        .ctx
        .problems
        .problem
        .columns()
        .iter()
        .map(|(col_id, col_def)| {
            if col_def.integrality() != column::Integrality::Integer {
                return 0;
            }
            if let Some(b) = worker.relaxation.trail.bounds(col_id) {
                if b.is_fixed() {
                    return b.lower();
                }
                let raw_val = primals_approx.get(col_id.slot()).copied().unwrap_or(0.0);
                return spawn::round_clamped_i64(raw_val).clamp(b.lower(), b.upper());
            }
            let raw_val = primals_approx.get(col_id.slot()).copied().unwrap_or(0.0);
            spawn::round_clamped_i64(raw_val)
        })
        .collect();
    let res = eval::evaluate_candidate_with_limit(
        spec.ctx,
        spec.shared.incumbent_bound,
        candidate::CandidatePoint::ReducedIntegral(point::Point::new(int_vals)),
        None,
        &mut worker.runtime.clock,
        cancel,
    );
    if let Some(inc) = res.incumbent {
        let mut polished_lb = node_lb.cloned();
        let best_inc = spec
            .shared
            .incumbent_bound
            .map_or(&inc.candidate.active_value, |cur| {
                cur.min(&inc.candidate.active_value)
            });
        if !eval::is_bound_dominated(
            &spec.ctx.problems.problem,
            spec.ctx.objective.cutoff_config.position,
            polished_lb.as_ref(),
            Some(best_inc),
        ) {
            polish_worker_dual_bound(spec, worker, Some(best_inc), None, &mut polished_lb, cancel);
        }
        let node_lb = polished_lb.as_ref();

        let converted = eval::lazy_rows_to_cuts(
            &res.lazy_rows,
            &spec.ctx.problems.postsolve,
            spec.ctx.objective.base_validity,
        );
        let lazy_cuts = converted.cuts.len();
        emitted_cuts.extend(converted.cuts);
        if res.lazy_rows.is_empty()
            && let Some(children) = spawn::tie_branch_children(
                &spec.ctx.problems.problem,
                &worker.relaxation.trail,
                node,
                node_lb,
                spec.ctx.objective.cutoff_config.position,
                spec.shared.incumbent_bound,
                &mut worker.runtime.node_allocator,
            )
        {
            worker.pending.metrics.tree.processed =
                worker.pending.metrics.tree.processed.saturating_add(1);
            worker.pending.metrics.tree.branched =
                worker.pending.metrics.tree.branched.saturating_add(1);
            return NodeStepKind::IntegralAccepted {
                children,
                incumbent: Some(inc),
                lazy_cuts,
            };
        }
        let dominated_by_new_inc = eval::is_bound_dominated(
            &spec.ctx.problems.problem,
            spec.ctx.objective.cutoff_config.position,
            node_lb,
            Some(&inc.candidate.active_value),
        );
        if res.lazy_rows.is_empty()
            && !dominated_by_new_inc
            && let Some(children) = spawn::fallback_branch_children_around(
                &spec.ctx.problems.problem,
                &worker.relaxation.trail,
                node,
                node_lb,
                Some(primals_approx),
                &mut worker.runtime.node_allocator,
            )
            && (children.len() == 2
                || (!spec.cfg.runtime.certified.is_on() && !children.is_empty()))
        {
            worker.pending.metrics.tree.processed =
                worker.pending.metrics.tree.processed.saturating_add(1);
            worker.pending.metrics.tree.branched =
                worker.pending.metrics.tree.branched.saturating_add(1);
            return NodeStepKind::IntegralAccepted {
                children,
                incumbent: Some(inc),
                lazy_cuts,
            };
        }
        worker.pending.metrics.tree.processed =
            worker.pending.metrics.tree.processed.saturating_add(1);
        worker.pending.metrics.tree.pruned = worker.pending.metrics.tree.pruned.saturating_add(1);
        return NodeStepKind::IntegralAccepted {
            children: Vec::new(),
            incumbent: Some(inc),
            lazy_cuts,
        };
    }

    if !res.lazy_rows.is_empty() {
        let converted = eval::lazy_rows_to_cuts(
            &res.lazy_rows,
            &spec.ctx.problems.postsolve,
            spec.ctx.objective.base_validity,
        );
        if converted.proved_infeasible {
            worker.pending.metrics.tree.processed =
                worker.pending.metrics.tree.processed.saturating_add(1);
            worker.pending.metrics.tree.pruned =
                worker.pending.metrics.tree.pruned.saturating_add(1);
            return NodeStepKind::IntegralRejected;
        }
        let lazy_cuts = converted.cuts.len();
        if lazy_cuts > 0 {
            emitted_cuts.extend(converted.cuts);
            let child_id = worker.runtime.node_allocator.next_id();
            let child_basis = worker
                .relaxation
                .node_lp
                .save_basis(basis::WeightRetention::Keep);
            let child = store::NodeRecord::new(
                child_id,
                node_lb.cloned(),
                node.bound.estimate,
                node.tree.depth.saturating_add(1),
                node.tree.generation,
                node.tree.lineage.clone(),
                node.payload.deltas.clone(),
            )
            .with_basis(Some(child_basis));
            worker.pending.metrics.tree.processed =
                worker.pending.metrics.tree.processed.saturating_add(1);
            let _ = lazy_cuts;
            return NodeStepKind::LazyReenqueue { child };
        }
    }

    if matches!(res.rejection, Some(candidate::RejectionReason::Cancelled)) {
        let mut updated = node.clone();
        updated.bound.lower = node_lb.cloned();
        updated.payload.basis = Some(
            worker
                .relaxation
                .node_lp
                .save_basis(basis::WeightRetention::Keep),
        );
        return NodeStepKind::Paused {
            task: store::PausedTask::new(
                worker.runtime.worker_id,
                node.id,
                node_lb.cloned(),
                node.tree.depth,
                node.tree.generation,
                store::PausedTaskKind::NodeLp,
            ),
            updated_node: updated,
        };
    }

    if let Some(children) = spawn::fallback_branch_children_around(
        &spec.ctx.problems.problem,
        &worker.relaxation.trail,
        node,
        node_lb,
        Some(primals_approx),
        &mut worker.runtime.node_allocator,
    ) && (children.len() == 2 || (!spec.cfg.runtime.certified.is_on() && !children.is_empty()))
    {
        worker.pending.metrics.tree.processed =
            worker.pending.metrics.tree.processed.saturating_add(1);
        worker.pending.metrics.tree.branched =
            worker.pending.metrics.tree.branched.saturating_add(1);
        return NodeStepKind::FallbackBranched { children };
    }

    if eval::is_exact_integral_rejection(spec.cfg.runtime.certified, res.rejection.as_ref()) {
        worker.pending.metrics.tree.processed =
            worker.pending.metrics.tree.processed.saturating_add(1);
        worker.pending.metrics.tree.pruned = worker.pending.metrics.tree.pruned.saturating_add(1);
        return NodeStepKind::IntegralRejected;
    }

    let mut updated = node.clone();
    updated.bound.lower = node_lb.cloned();
    updated.payload.basis = Some(
        worker
            .relaxation
            .node_lp
            .save_basis(basis::WeightRetention::Keep),
    );
    NodeStepKind::Paused {
        task: store::PausedTask::new(
            worker.runtime.worker_id,
            node.id,
            node_lb.cloned(),
            node.tree.depth,
            node.tree.generation,
            store::PausedTaskKind::NodeLp,
        ),
        updated_node: updated,
    }
}

fn polish_worker_dual_bound(
    spec: &NodeRunSpec<'_>,
    worker: &mut worker::WorkerState,
    incumbent: Option<&number::Rational>,
    raw_sb: Option<&mut Option<number::Rational>>,
    node_lb: &mut Option<number::Rational>,
    cancel: Option<&AtomicBool>,
) {
    let pol = eval::polish_optimal_dual_bound(
        &mut worker.relaxation.node_lp,
        spec.ctx.objective.cutoff_config,
        spec.cfg.runtime.certified,
        incumbent,
        node_lb.as_ref(),
        &mut worker.runtime.clock,
        cancel,
    );
    if pol.spent_raw > 0 {
        worker.pending.metrics.record_node_lp(pol.spent_raw);
    }
    pol.apply_monotone(raw_sb, node_lb);
}

#[cfg(feature = "vipr")]
fn extract_lp_basis_leaf_hint(
    certified: config::types::CertifiedMode,
    node_lp: &mut lp_node::NodeLp,
) -> Option<vipr::leaf::OwnedLeafHint> {
    if !certified.is_on() {
        return None;
    }

    vipr::leaf::extract_node_lp_basis_hint(node_lp).map(vipr::leaf::OwnedLeafHint::Basis)
}

#[cfg(feature = "vipr")]
fn extract_farkas_leaf_hint(
    certified: config::types::CertifiedMode,
    farkas: &lp_node::NodeFarkas,
) -> Option<vipr::leaf::OwnedLeafHint> {
    if !certified.is_on() {
        return None;
    }

    vipr::leaf::extract_node_farkas_hint(farkas).map(vipr::leaf::OwnedLeafHint::Farkas)
}

#[cfg(feature = "vipr")]
fn closes_as_optimal_leaf(kind: &NodeStepKind) -> bool {
    match kind {
        NodeStepKind::IntegralRejected => true,
        NodeStepKind::IntegralAccepted { children, .. } => children.is_empty(),
        _ => false,
    }
}
