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
pub mod candidate;
pub mod conflict;
pub mod state;
pub mod store;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};

use num_traits::ToPrimitive as _;
use thiserror::Error;

use milp_core::model::{column, level, problem, row};
use milp_core::space::{lazy, point, validity};
use milp_core::{clock, domain, row_origin};
use milp_cuts::{cut, pool, round, settings as cut_settings};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, propagation, solver};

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
/// Maximum simplex pivots permitted per node LP solve inside multi-worker epochs.
pub(crate) const PARALLEL_CHUNK_MAX_PIVOTS: u32 = 2_500;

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

/// Shared read-only frontier slices supplied to a node step.
#[derive(Clone, Copy)]
pub(crate) struct NodeSharedSlice<'a> {
    pub global_fixings: &'a [state::GlobalFixing],
    pub incumbent_bound: Option<&'a number::Rational>,
    pub parallel_workers: bool,
}

/// Feature and work-budget toggles governing one node step.
#[derive(Clone, Copy)]
pub(crate) struct NodeRunLimits {
    pub chunked_slice: bool,
    pub run_tree_cuts: bool,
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

/// Mutable conflict, cut-pool, and pseudocost references updated during a node step.
pub(crate) struct NodeSolveTables<'a> {
    pub pseudocosts: &'a mut branch::PseudocostTable,
    pub clauses: Option<&'a mut conflict::ConflictClauseStore>,
    pub cut_pool: Option<&'a mut pool::CutPool>,
    pub cancel: Option<&'a AtomicBool>,
}

/// Relaxation solution values extracted from an optimal non-integral node LP.
pub(crate) struct FractionalLpSummary {
    pub node_lb: number::Rational,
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
}

/// Candidate evaluation result breakdown with separated lazy cuts and rejection reason.
pub(crate) struct CandidateCheckResult {
    pub incumbent: Option<state::IncumbentState>,
    pub lazy_rows: Vec<(lazy::Id, row::Row)>,
    pub rejection: Option<candidate::RejectionReason>,
}

/// Parent context passed to [`spawn_from_choice`].
#[non_exhaustive]
pub struct SpawnParent<'a> {
    /// Parent search-tree node record.
    pub parent: &'a store::NodeRecord,
    /// Exact dual lower bound valid for spawned children.
    pub node_lb: number::Rational,
    /// Parent LP relaxation floating-point objective for pseudocost estimation.
    pub parent_obj: f64,
    /// Saved parent LP basis snapshot for child warm-starting.
    pub parent_basis: basis::BasisSnapshot,
}

impl<'a> SpawnParent<'a> {
    /// Creates a [`SpawnParent`] context from parent search-tree state.
    #[must_use]
    pub const fn new(
        parent: &'a store::NodeRecord,
        node_lb: number::Rational,
        parent_obj: f64,
        parent_basis: basis::BasisSnapshot,
    ) -> Self {
        Self {
            parent,
            node_lb,
            parent_obj,
            parent_basis,
        }
    }
}

/// Executes the unified search-node pipeline (`fixings` -> `deltas` -> `activity` -> `clauses`
/// -> `node_lp` -> optional `tree_cuts` -> `fathom`/`evaluate`/`on_fractional`), preserving `trail`
/// and `node_lp` undo marks on every exit path.
pub(crate) fn run_node_step<F>(
    spec: &NodeRunSpec<'_>,
    node: &mut store::NodeRecord,
    worker: &mut state::WorkerState,
    tables: &mut NodeSolveTables<'_>,
    on_fractional: F,
) -> Result<NodeStepResult, NodeStepError>
where
    F: FnOnce(
        &mut state::WorkerState,
        &NodeRunSpec<'_>,
        &store::NodeRecord,
        FractionalNodeState,
        &mut NodeSolveTables<'_>,
    ) -> Result<FractionalResolution, NodeStepError>,
{
    let lp_mark = worker.relaxation.node_lp.mark();
    let trail_mark = worker.relaxation.trail.mark();
    worker.relaxation.node_lp.set_lineage(node.lineage.clone());

    let epoch_start_raw = worker.runtime.clock.spent_raw();
    let result = run_node_step_inner(spec, node, worker, tables, epoch_start_raw, on_fractional);

    worker.relaxation.trail.undo(trail_mark);
    let _ = worker.relaxation.node_lp.undo(lp_mark);

    result
}

fn run_node_step_inner<F>(
    spec: &NodeRunSpec<'_>,
    node: &mut store::NodeRecord,
    worker: &mut state::WorkerState,
    tables: &mut NodeSolveTables<'_>,
    epoch_start_raw: u64,
    on_fractional: F,
) -> Result<NodeStepResult, NodeStepError>
where
    F: FnOnce(
        &mut state::WorkerState,
        &NodeRunSpec<'_>,
        &store::NodeRecord,
        FractionalNodeState,
        &mut NodeSolveTables<'_>,
    ) -> Result<FractionalResolution, NodeStepError>,
{
    let domain_empty = tighten_node_domain(spec, node, worker, tables);
    if domain_empty {
        worker.pending.metrics.tree.processed =
            worker.pending.metrics.tree.processed.saturating_add(1);
        worker.pending.metrics.tree.pruned = worker.pending.metrics.tree.pruned.saturating_add(1);
        return Ok(NodeStepResult {
            kind: NodeStepKind::DomainCrossed,
            emitted_cuts: Vec::new(),
            applied_cut_refs: Vec::new(),
        });
    }

    if let Some(snap) = &node.basis {
        let _ = worker.relaxation.node_lp.load_basis(snap);
    }

    let lp_cutoff = spec
        .shared
        .incumbent_bound
        .and_then(|inc| spec.ctx.objective.cutoff_config.safe_lp_cutoff(inc));
    let (mut lp_outcome, chunk_pivots, hit_work_limit) =
        solve_node_lp_relaxation(spec, worker, tables.cancel, epoch_start_raw, lp_cutoff)?;

    let mut emitted_cuts = Vec::new();
    let mut applied_cut_refs = Vec::new();
    if spec.limits.run_tree_cuts
        && !hit_work_limit
        && matches!(lp_outcome, lp_node::NodeOutcome::Optimal { .. })
        && spec.cfg.cuts.policy.enabled.is_on()
        && !spec.cfg.certified.is_on()
    {
        let slice_elapsed = worker
            .runtime
            .clock
            .spent_raw()
            .saturating_sub(epoch_start_raw);
        let within_slice =
            !spec.limits.chunked_slice || slice_elapsed < spec.cfg.work.slice.epoch_slice.get();
        if within_slice && let Some(pool) = tables.cut_pool.as_deref_mut() {
            let cut_before = worker.runtime.clock.spent_raw();
            let mut cut_settings = spec
                .cfg
                .cuts
                .to_cut_settings_with_families(spec.limits.effective_cut_families);
            if spec.shared.parallel_workers {
                cut_settings.cglp.stall_limit = cut_settings::Count::new(1);
            }
            let round_req = round::RoundRequest::new(
                spec.ctx.objective.active_level,
                node_validity(spec.ctx, node),
                &spec.ctx.problems.structure,
                cut_settings,
            )
            .with_cancel(tables.cancel);
            let round_out = round::CutRound::new().run(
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
            for rref in &round_out.applied_refs {
                applied_cut_refs.push(*rref);
                if let Some(pref) = rref.pool()
                    && let Some(rec) = pool.get(pref)
                    && rec.cut().validity().region() == validity::Region::Global
                {
                    emitted_cuts.push(rec.cut().clone());
                }
            }
            if !round_out.applied_refs.is_empty() {
                let mut re_req = lp_node::NodeSolveRequest::default();
                re_req.pivot_limit = solver::PivotLimit::new(chunk_pivots);
                re_req.cutoff = lp_cutoff;
                re_req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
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
            }
        }
    }

    let kind = match lp_outcome {
        lp_node::NodeOutcome::Infeasible { farkas } => {
            if let Some((_row, cols)) = conflict::ConflictAnalyzer::analyze_farkas(
                &farkas,
                &spec.ctx.problems.problem,
                spec.ctx.objective.active_level,
                &node.lineage,
                usize::try_from(spec.cfg.conflict.limits.support_cap).unwrap_or(256),
            ) && !cols.is_empty()
            {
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
            worker.pending.metrics.tree.processed =
                worker.pending.metrics.tree.processed.saturating_add(1);
            worker.pending.metrics.tree.pruned =
                worker.pending.metrics.tree.pruned.saturating_add(1);
            NodeStepKind::ClosedInfeasible
        }
        lp_node::NodeOutcome::Cutoff { .. } => {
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
            UnsolvedNodeStatus {
                epoch_start_raw,
                hit_work_limit,
                chunk_pivots,
                cause,
                safe_bound,
            },
        ),
        lp_node::NodeOutcome::Optimal {
            objective_approx,
            safe_bound,
            primals_approx,
            ..
        } => {
            let node_lb = safe_bound
                .map(|b| {
                    spec.ctx
                        .objective
                        .cutoff_config
                        .bound_from_safe(&b)
                        .max(node.lower_bound.clone())
                })
                .unwrap_or_else(|| node.lower_bound.clone());

            let dominated = spec.shared.incumbent_bound.is_some_and(|inc| {
                match spec.ctx.objective.cutoff_config.position {
                    level::Position::Earlier => node_lb >= *inc,
                    level::Position::Last => {
                        node_lb > *inc
                            || (node_lb == *inc
                                && spec.ctx.problems.problem.tie().entries().is_empty())
                    }
                }
            });

            if dominated {
                worker.pending.metrics.tree.processed =
                    worker.pending.metrics.tree.processed.saturating_add(1);
                worker.pending.metrics.tree.pruned =
                    worker.pending.metrics.tree.pruned.saturating_add(1);
                NodeStepKind::ClosedDominated
            } else {
                let cands_opt = worker.relaxation.node_lp.iterate().map(|iter| {
                    let frac_ppm =
                        compute_fractionality_ppm(&spec.ctx.problems.problem, &primals_approx);
                    worker.pending.metrics.record_fractionality_ppm(frac_ppm);
                    worker.policies.branch_scheduler.collect_candidates(
                        &spec.ctx.problems.problem,
                        &iter,
                        &worker.relaxation.trail,
                    )
                });

                if let Some(cands) = cands_opt {
                    if cands.is_empty() {
                        evaluate_integral_node(
                            spec,
                            node,
                            worker,
                            tables.cancel,
                            &node_lb,
                            &primals_approx,
                            &mut emitted_cuts,
                        )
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
                    fallback_or_pause_node(spec, node, worker, node_lb)
                }
            }
        }
        _ => fallback_or_pause_node(spec, node, worker, node.lower_bound.clone()),
    };

    Ok(NodeStepResult {
        kind,
        emitted_cuts,
        applied_cut_refs,
    })
}

fn tighten_node_domain(
    spec: &NodeRunSpec<'_>,
    node: &store::NodeRecord,
    worker: &mut state::WorkerState,
    tables: &mut NodeSolveTables<'_>,
) -> bool {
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
            node.depth,
            conflict::TrailReason::GlobalFixing,
            spec.ctx.objective.base_validity,
        ) == conflict::TightenOutcome::Empty
            || matches!(
                worker
                    .relaxation
                    .node_lp
                    .tighten(fixing.column, fixing.side, fixing.value),
                Ok(solver::Tightened::Empty)
            )
        {
            return true;
        }
    }

    for delta in &node.deltas {
        if worker.relaxation.trail.tighten(
            delta.column,
            delta.side,
            delta.value,
            node.depth,
            conflict::TrailReason::Branch,
            spec.ctx.objective.base_validity,
        ) == conflict::TightenOutcome::Empty
            || matches!(
                worker
                    .relaxation
                    .node_lp
                    .tighten(delta.column, delta.side, delta.value),
                Ok(solver::Tightened::Empty)
            )
        {
            return true;
        }
    }

    let prop_ops = if node.depth == 0 {
        NODE_PROP_ROOT_OPS
    } else if node.depth <= 12 {
        NODE_PROP_SHALLOW_OPS
    } else {
        NODE_PROP_DEEP_OPS
    };
    if !spec.cfg.certified.is_on()
        && worker.propagate_activity_deltas(
            spec.ctx,
            spec.shared.global_fixings,
            &node.deltas,
            prop_ops,
            node.depth,
        ) == propagation::activity::PropagationVerdict::Empty
    {
        return true;
    }

    if spec.cfg.conflict.switches.clauses.is_on()
        && let Some(clauses) = tables.clauses.as_deref_mut()
        && let conflict::ClausePropagationOutcome::Conflict { clause, .. } = clauses.propagate(
            &mut worker.relaxation.trail,
            spec.ctx.objective.active_level,
            Some(&node.lineage),
            node.depth,
            spec.cfg.conflict.work.sweep_cap,
        )
    {
        let res = conflict::ConflictAnalyzer::resolve_1uip(
            &spec.ctx.problems.problem,
            &worker.relaxation.trail,
            conflict::ConflictSeed::Clause(clause),
            node.depth,
            spec.ctx.objective.active_level,
            clauses,
            &BTreeSet::new(),
        );
        if !res.learned_columns.is_empty() {
            tables.pseudocosts.step_conflict_decay();
            for col in res.learned_columns {
                tables.pseudocosts.bump_conflict(col, 1.0);
                worker.pending.pseudocosts.conflict_bumps.push((col, 1.0));
            }
            worker.pending.metrics.cuts.conflicts_learned = worker
                .pending
                .metrics
                .cuts
                .conflicts_learned
                .saturating_add(1);
        }
        return true;
    }

    false
}

fn solve_node_lp_relaxation(
    spec: &NodeRunSpec<'_>,
    worker: &mut state::WorkerState,
    cancel: Option<&AtomicBool>,
    epoch_start_raw: u64,
    lp_cutoff: Option<i64>,
) -> Result<(lp_node::NodeOutcome, u32, bool), NodeStepError> {
    let max_pivots = spec.cfg.lp.pivots.max_node_pivots.get();
    let chunk_pivots = if spec.shared.parallel_workers {
        max_pivots.min(PARALLEL_CHUNK_MAX_PIVOTS)
    } else {
        max_pivots
    };

    if !spec.limits.chunked_slice {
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
        return Ok((out, chunk_pivots, false));
    }

    let slice_cap = spec.cfg.work.slice.epoch_slice.get();
    let mut pivots_rem = chunk_pivots;
    let mut hit_work_limit = false;
    let lp_before = worker.runtime.clock.spent_raw();
    let lp_outcome = loop {
        let step_pivots = pivots_rem.clamp(1, NODE_LP_STEP_PIVOTS);
        let mut req = lp_node::NodeSolveRequest::default();
        req.pivot_limit = solver::PivotLimit::new(step_pivots);
        req.cutoff = lp_cutoff;
        req.bound_policy = lp_node::BoundEvaluationPolicy::Each;
        let step_out =
            worker
                .relaxation
                .node_lp
                .solve_with_cancel(req, &mut worker.runtime.clock, cancel)?;
        pivots_rem = pivots_rem.saturating_sub(step_pivots);
        let elapsed_slice = worker
            .runtime
            .clock
            .spent_raw()
            .saturating_sub(epoch_start_raw);
        if !spec.shared.parallel_workers
            && spec
                .limits
                .single_work_remaining
                .is_some_and(|rem| worker.runtime.clock.unflushed_raw() >= rem)
        {
            hit_work_limit = true;
        }
        let stop_chunk = !matches!(
            step_out,
            lp_node::NodeOutcome::Unsolved {
                cause: lp_node::NodeUnsolvedCause::Budget,
                ..
            }
        ) || pivots_rem == 0
            || hit_work_limit
            || cancel.is_some_and(|c| c.load(Ordering::Acquire))
            || (spec.shared.parallel_workers && elapsed_slice >= slice_cap);
        if stop_chunk {
            break step_out;
        }
    };
    let lp_spent = worker.runtime.clock.spent_raw().saturating_sub(lp_before);
    worker.pending.metrics.record_node_lp(lp_spent);

    Ok((lp_outcome, chunk_pivots, hit_work_limit))
}

struct UnsolvedNodeStatus {
    epoch_start_raw: u64,
    hit_work_limit: bool,
    chunk_pivots: u32,
    cause: lp_node::NodeUnsolvedCause,
    safe_bound: Option<number::Rational>,
}

fn handle_unsolved_node(
    spec: &NodeRunSpec<'_>,
    node: &mut store::NodeRecord,
    worker: &mut state::WorkerState,
    status: UnsolvedNodeStatus,
) -> NodeStepKind {
    let lb = status
        .safe_bound
        .map(|b| {
            spec.ctx
                .objective
                .cutoff_config
                .bound_from_safe(&b)
                .max(node.lower_bound.clone())
        })
        .unwrap_or_else(|| node.lower_bound.clone());
    let slice_cap = spec.cfg.work.slice.epoch_slice.get();
    let elapsed_slice = worker
        .runtime
        .clock
        .spent_raw()
        .saturating_sub(status.epoch_start_raw);
    let should_pause = status.hit_work_limit
        || status.cause == lp_node::NodeUnsolvedCause::Cancelled
        || (spec.limits.chunked_slice
            && status.cause == lp_node::NodeUnsolvedCause::Budget
            && (elapsed_slice >= slice_cap
                || status.chunk_pivots < spec.cfg.lp.pivots.max_node_pivots.get()));
    if should_pause {
        node.lower_bound = lb.clone();
        node.basis = Some(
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
                node.depth,
                node.generation,
                store::PausedTaskKind::NodeLp,
            ),
            updated_node: node.clone(),
        };
    }

    fallback_or_pause_node(spec, node, worker, lb)
}

fn evaluate_integral_node(
    spec: &NodeRunSpec<'_>,
    node: &store::NodeRecord,
    worker: &mut state::WorkerState,
    cancel: Option<&AtomicBool>,
    node_lb: &number::Rational,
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
            let raw_val = primals_approx.get(col_id.slot()).copied().unwrap_or(0.0);
            if col_def.integrality() == column::Integrality::Integer {
                round_clamped_i64(raw_val)
            } else {
                0
            }
        })
        .collect();
    let res = evaluate_candidate_with_limit(
        spec.ctx,
        spec.shared.incumbent_bound,
        candidate::CandidatePoint::ReducedIntegral(point::Point::new(int_vals)),
        None,
        &mut worker.runtime.clock,
        cancel,
    );
    if let Some(inc) = res.incumbent {
        let lazy_cuts = res.lazy_rows.len();
        if !res.lazy_rows.is_empty() {
            emitted_cuts.extend(lazy_rows_to_cuts(
                &res.lazy_rows,
                spec.ctx.objective.base_validity,
            ));
        }
        if res.lazy_rows.is_empty()
            && let Some(children) = tie_branch_children(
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
        let lazy_cuts = res.lazy_rows.len();
        emitted_cuts.extend(lazy_rows_to_cuts(
            &res.lazy_rows,
            spec.ctx.objective.base_validity,
        ));
        let child_id = worker.runtime.node_allocator.next_id();
        let child_basis = worker
            .relaxation
            .node_lp
            .save_basis(basis::WeightRetention::Keep);
        let child = store::NodeRecord::new(
            child_id,
            node.lower_bound.clone(),
            node.estimate,
            node.depth.saturating_add(1),
            node.generation,
            node.lineage.clone(),
            node.deltas.clone(),
        )
        .with_basis(Some(child_basis));
        worker.pending.metrics.tree.processed =
            worker.pending.metrics.tree.processed.saturating_add(1);
        let _ = lazy_cuts;
        return NodeStepKind::LazyReenqueue { child };
    }

    if matches!(res.rejection, Some(candidate::RejectionReason::Cancelled)) {
        let mut updated = node.clone();
        updated.lower_bound = node_lb.clone();
        return NodeStepKind::Paused {
            task: store::PausedTask::new(
                worker.runtime.worker_id,
                node.id,
                node_lb.clone(),
                node.depth,
                node.generation,
                store::PausedTaskKind::NodeLp,
            ),
            updated_node: updated,
        };
    }

    worker.pending.metrics.tree.processed = worker.pending.metrics.tree.processed.saturating_add(1);
    worker.pending.metrics.tree.pruned = worker.pending.metrics.tree.pruned.saturating_add(1);
    NodeStepKind::IntegralRejected
}

fn fallback_or_pause_node(
    spec: &NodeRunSpec<'_>,
    node: &store::NodeRecord,
    worker: &mut state::WorkerState,
    node_lb: number::Rational,
) -> NodeStepKind {
    if let Some(children) = fallback_branch_children(
        &spec.ctx.problems.problem,
        &worker.relaxation.trail,
        node,
        &node_lb,
        &mut worker.runtime.node_allocator,
    ) && (children.len() == 2 || (!spec.cfg.certified.is_on() && !children.is_empty()))
    {
        worker.pending.metrics.tree.processed =
            worker.pending.metrics.tree.processed.saturating_add(1);
        worker.pending.metrics.tree.branched =
            worker.pending.metrics.tree.branched.saturating_add(1);
        return NodeStepKind::FallbackBranched { children };
    }

    let mut updated = node.clone();
    updated.lower_bound = node_lb.clone();
    updated.basis = Some(
        worker
            .relaxation
            .node_lp
            .save_basis(basis::WeightRetention::Keep),
    );
    NodeStepKind::Paused {
        task: store::PausedTask::new(
            worker.runtime.worker_id,
            node.id,
            node_lb,
            node.depth,
            node.generation,
            store::PausedTaskKind::NodeLp,
        ),
        updated_node: updated,
    }
}

/// Evaluates an integral/reduced candidate against `ctx` and optional `incumbent_bound`.
pub(crate) fn evaluate_candidate_with_limit(
    ctx: &state::LevelContext,
    incumbent_bound: Option<&number::Rational>,
    cand: candidate::CandidatePoint,
    pivot_limit: Option<solver::PivotLimit>,
    work_clock: &mut clock::WorkClock,
    cancel: Option<&AtomicBool>,
) -> CandidateCheckResult {
    let mut eval_ctx = candidate::EvaluationContext::new(
        &ctx.problems.original_problem,
        &ctx.problems.postsolve,
        ctx.objective.active_level,
    )
    .with_held(&ctx.objective.held_limits)
    .with_cancel(cancel);
    eval_ctx.pivot_limit = pivot_limit;
    if let (Some(rm), Some(rs)) = (&ctx.raw.raw_model, &ctx.raw.rescale) {
        eval_ctx = eval_ctx.with_raw(rm, rs);
    }
    if let Some(inc) = incumbent_bound {
        eval_ctx = eval_ctx.with_cutoff(inc.clone(), candidate::CutoffRule::AtMost);
    }
    match candidate::CandidateEvaluator::new().evaluate(&eval_ctx, cand, work_clock) {
        candidate::EvaluationOutcome::Accepted {
            candidate: acc,
            separated_lazy_rows,
        } => CandidateCheckResult {
            incumbent: Some(state::IncumbentState::from_accepted(
                &ctx.problems.original_problem,
                acc,
            )),
            lazy_rows: separated_lazy_rows,
            rejection: None,
        },
        candidate::EvaluationOutcome::Rejected {
            reason,
            violated_lazy_rows,
        } => CandidateCheckResult {
            incumbent: None,
            lazy_rows: violated_lazy_rows,
            rejection: Some(reason),
        },
    }
}

/// Converts separated globally valid lazy rows into canonical [`cut::Cut`] entries.
#[must_use]
pub fn lazy_rows_to_cuts(rows: &[(lazy::Id, row::Row)], base: validity::Validity) -> Vec<cut::Cut> {
    let mut out = Vec::new();
    let proof = cut::CutProof::combined(
        base,
        cut::CombinedProof::new(Vec::new(), Vec::new(), 1, cut::RoundMode::Exact),
    );
    for (_, r) in rows {
        let mut sorted: Vec<(column::Id, i64)> = Vec::with_capacity(r.terms().len());
        for &(col, coeff) in r.terms() {
            if coeff == 0 {
                continue;
            }
            if let Some(last) = sorted.last_mut()
                && last.0 == col
            {
                last.1 = last.1.saturating_add(coeff);
            } else {
                sorted.push((col, coeff));
            }
        }
        sorted.sort_by_key(|(c, _)| *c);
        sorted.dedup_by(|(c1, k1), (c2, k2)| {
            if c1 == c2 {
                *k2 = k2.saturating_add(*k1);
                true
            } else {
                false
            }
        });
        sorted.retain(|&(_, coeff)| coeff != 0);
        if sorted.is_empty() {
            continue;
        }
        let (lo, hi) = r.domain_range().bounds();
        if let Some(u) = hi
            && let Ok(c) = cut::Cut::new(sorted.clone(), u, cut::SeparatorSlot::Mir, proof.clone())
        {
            out.push(c);
        }
        if let Some(l) = lo
            && let Some(neg_l) = l.checked_neg()
        {
            let neg_terms: Option<Vec<(column::Id, i64)>> = sorted
                .iter()
                .map(|&(col, coeff)| coeff.checked_neg().map(|nc| (col, nc)))
                .collect();
            if let Some(nt) = neg_terms
                && let Ok(c) = cut::Cut::new(nt, neg_l, cut::SeparatorSlot::Mir, proof.clone())
            {
                out.push(c);
            }
        }
    }

    out
}

/// Computes node validity joined along `node.lineage` back to `ctx.objective.base_validity`.
#[must_use]
pub(crate) fn node_validity(
    ctx: &state::LevelContext,
    node: &store::NodeRecord,
) -> validity::Validity {
    let local = node
        .lineage
        .node()
        .map_or(ctx.objective.base_validity, validity::Validity::below);

    ctx.objective
        .base_validity
        .join_along(local, &node.lineage)
        .unwrap_or(ctx.objective.base_validity)
}

/// Computes integer variable fractionality ratio in parts-per-million (`0..=1_000_000`).
#[must_use]
pub(crate) fn compute_fractionality_ppm(problem: &problem::MipProblem, primals: &[f64]) -> u64 {
    let mut total = 0_u64;
    let mut frac = 0_u64;
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        total = total.saturating_add(1);
        let val = primals.get(col_id.slot()).copied().unwrap_or(0.0);
        if val.is_finite() && (val - val.round()).abs() > INTEGRALITY_EPS {
            frac = frac.saturating_add(1);
        }
    }
    if total == 0 {
        return 0;
    }

    frac.saturating_mul(metrics::PPM_SCALE) / total
}

/// Tightens child exact lower bounds from strong branching onto the level objective offset and
/// integer grid step.
#[must_use]
pub fn tighten_branch_choice(
    cutoff: &state::LevelCutoffConfig,
    choice: Option<branch::BranchChoice>,
) -> Option<branch::BranchChoice> {
    match choice {
        Some(branch::BranchChoice::Branch {
            candidate,
            down_bound,
            up_bound,
        }) => Some(branch::BranchChoice::Branch {
            candidate,
            down_bound: down_bound.map(|b| cutoff.bound_from_safe(&b)),
            up_bound: up_bound.map(|b| cutoff.bound_from_safe(&b)),
        }),
        other => other,
    }
}

/// Converts a [`branch::BranchChoice`] into child [`store::NodeRecord`]s, updating `worker` metrics.
pub fn spawn_from_choice(
    choice: Option<branch::BranchChoice>,
    parent_ctx: SpawnParent<'_>,
    pseudocosts: &branch::PseudocostTable,
    worker: &mut state::WorkerState,
    spawned: &mut Vec<store::NodeRecord>,
) {
    let SpawnParent {
        parent,
        node_lb,
        parent_obj,
        parent_basis,
    } = parent_ctx;
    match choice {
        None | Some(branch::BranchChoice::Prune) => {
            worker.pending.metrics.tree.pruned =
                worker.pending.metrics.tree.pruned.saturating_add(1);
        }
        Some(branch::BranchChoice::Fix(fixes)) => {
            let mut deltas = parent.deltas.clone();
            for f in fixes {
                deltas.push(store::NodeBoundDelta::new(f.column, f.side, f.value));
            }
            let child_id = worker.runtime.node_allocator.next_id();
            let child_lineage = parent
                .lineage
                .child(child_id.to_space_node_id(u32::from(parent.generation)));
            let child = store::NodeRecord::new(
                child_id,
                node_lb,
                parent_obj,
                parent.depth.saturating_add(1),
                parent.generation,
                child_lineage,
                deltas,
            )
            .with_basis(Some(parent_basis));
            worker.pending.metrics.tree.branched =
                worker.pending.metrics.tree.branched.saturating_add(1);
            spawned.push(child);
        }
        Some(branch::BranchChoice::Branch {
            candidate,
            down_bound,
            up_bound,
        }) => {
            let next_depth = parent.depth.saturating_add(1);
            let mut down_deltas = parent.deltas.clone();
            down_deltas.push(store::NodeBoundDelta::new(
                candidate.column,
                domain::Side::Upper,
                candidate.below,
            ));
            let down_id = worker.runtime.node_allocator.next_id();
            let down_lineage = parent
                .lineage
                .child(down_id.to_space_node_id(u32::from(parent.generation)));
            let est_down = parent_obj
                + pseudocosts.estimate(
                    candidate.column,
                    branch::BranchDirection::Down,
                    candidate.dist_down,
                );
            spawned.push(
                store::NodeRecord::new(
                    down_id,
                    down_bound
                        .unwrap_or_else(|| node_lb.clone())
                        .max(node_lb.clone()),
                    est_down,
                    next_depth,
                    parent.generation,
                    down_lineage,
                    down_deltas,
                )
                .with_basis(Some(parent_basis.clone())),
            );

            if let Some(up_val) = candidate.below.checked_add(1) {
                let mut up_deltas = parent.deltas.clone();
                up_deltas.push(store::NodeBoundDelta::new(
                    candidate.column,
                    domain::Side::Lower,
                    up_val,
                ));
                let up_id = worker.runtime.node_allocator.next_id();
                let up_lineage = parent
                    .lineage
                    .child(up_id.to_space_node_id(u32::from(parent.generation)));
                let est_up = parent_obj
                    + pseudocosts.estimate(
                        candidate.column,
                        branch::BranchDirection::Up,
                        candidate.dist_up,
                    );
                spawned.push(
                    store::NodeRecord::new(
                        up_id,
                        up_bound.unwrap_or_else(|| node_lb.clone()).max(node_lb),
                        est_up,
                        next_depth,
                        parent.generation,
                        up_lineage,
                        up_deltas,
                    )
                    .with_basis(Some(parent_basis)),
                );
            }
            worker.pending.metrics.tree.branched =
                worker.pending.metrics.tree.branched.saturating_add(1);
        }
    }
}

/// Runs sequential reliability/strong branching and spawns child nodes for a fractional node.
pub(crate) fn branch_fractional_inline(
    spec: &NodeRunSpec<'_>,
    node: &store::NodeRecord,
    frac: FractionalNodeState,
    worker: &mut state::WorkerState,
    pseudocosts: &mut branch::PseudocostTable,
    budget: branch::BranchBudget,
    cancel: Option<&AtomicBool>,
) -> (Vec<store::NodeRecord>, Option<branch::BranchCandidate>) {
    let sb_before = worker.runtime.clock.spent_raw();
    let branch_req = branch::BranchRequest::new(
        &spec.cfg.branch,
        frac.lp.objective_approx,
        spec.ctx.objective.active_level,
        &node.lineage,
        budget,
    )
    .with_parent_basis(Some(&frac.parent_basis))
    .with_cutoff_and_cancel(frac.lp.lp_cutoff, cancel);
    let ordered = worker.policies.branch_scheduler.order_candidates(
        &frac.candidates,
        pseudocosts,
        spec.cfg.branch.hybrid,
    );
    let (mut choice, pruned_cand, probes) =
        if frac.candidates.len() <= 1 || budget.lookahead == 0 || budget.max_probes == 0 {
            (
                ordered
                    .first()
                    .copied()
                    .map(|(cand, _)| branch::BranchChoice::Branch {
                        candidate: cand,
                        down_bound: None,
                        up_bound: None,
                    }),
                None,
                0_u64,
            )
        } else {
            worker
                .policies
                .branch_scheduler
                .select_branch_counted_with_witness(
                    &mut worker.relaxation.node_lp,
                    &frac.candidates,
                    &branch_req,
                    pseudocosts,
                    &mut worker.runtime.clock,
                )
        };
    if spec.cfg.certified.is_on()
        && let Some(branch::BranchChoice::Fix(ref fixes)) = choice
        && fixes.len() > 1
        && let Some(first_cand) = frac.candidates.first().copied()
    {
        choice = Some(branch::BranchChoice::Branch {
            candidate: first_cand,
            down_bound: None,
            up_bound: None,
        });
    }

    let sb_spent = worker.runtime.clock.spent_raw().saturating_sub(sb_before);
    worker
        .pending
        .metrics
        .record_phase(metrics::Phase::StrongBranching, sb_spent);
    worker.pending.metrics.tree.events.strong_probes = worker
        .pending
        .metrics
        .tree
        .events
        .strong_probes
        .saturating_add(probes);
    worker.pending.metrics.tree.processed = worker.pending.metrics.tree.processed.saturating_add(1);

    let choice = tighten_branch_choice(&spec.ctx.objective.cutoff_config, choice);
    let mut spawned = Vec::with_capacity(2);
    spawn_from_choice(
        choice,
        SpawnParent::new(
            node,
            frac.lp.node_lb,
            frac.lp.objective_approx,
            frac.parent_basis,
        ),
        pseudocosts,
        worker,
        &mut spawned,
    );

    (spawned, pruned_cand)
}

/// Branches on an unfixed integer variable participating in the final tie-breaking vector when
/// LP vertex integer values are integral but non-tie coordinates still have slack.
pub(crate) fn tie_branch_children(
    problem: &problem::MipProblem,
    trail: &conflict::DomainTrail,
    node: &store::NodeRecord,
    node_lb: &number::Rational,
    cutoff_pos: level::Position,
    incumbent_bound: Option<&number::Rational>,
    allocator: &mut store::WorkerNodeAllocator,
) -> Option<Vec<store::NodeRecord>> {
    if cutoff_pos != level::Position::Last || problem.tie().entries().is_empty() {
        return None;
    }
    if incumbent_bound.is_some_and(|inc| node_lb > inc) {
        return None;
    }
    for entry in problem.tie().entries() {
        if entry.scale() == 0 {
            continue;
        }
        let col_id = entry.column();
        let Some(col_def) = problem.columns().get(col_id) else {
            continue;
        };
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(b) = trail.bounds(col_id) else {
            continue;
        };
        if b.is_fixed() {
            continue;
        }
        return Some(build_interval_branch_children(
            col_id, b, node, node_lb, allocator,
        ));
    }

    None
}

/// Falls back to interval bisection on the first unfixed integer variable when no simplex
/// iterate or branching candidate is available.
pub(crate) fn fallback_branch_children(
    problem: &problem::MipProblem,
    trail: &conflict::DomainTrail,
    node: &store::NodeRecord,
    node_lb: &number::Rational,
    allocator: &mut store::WorkerNodeAllocator,
) -> Option<Vec<store::NodeRecord>> {
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(b) = trail.bounds(col_id) else {
            continue;
        };
        if b.is_fixed() {
            continue;
        }
        return Some(build_interval_branch_children(
            col_id, b, node, node_lb, allocator,
        ));
    }

    None
}

/// Records canonical [`clock::NODE_BASE_OPS`], path delta ops, and child spawn ops once per processed
/// node step.
pub(crate) fn record_node_clock_ops(
    worker: &mut state::WorkerState,
    node: &store::NodeRecord,
    spawned_len: usize,
) {
    let processed = worker.pending.metrics.tree.processed;
    if processed == 0 {
        return;
    }
    let path_ops = u64::try_from(node.deltas.len())
        .unwrap_or(0)
        .saturating_mul(NODE_PATH_OP_WEIGHT);
    let child_ops = u64::try_from(spawned_len)
        .unwrap_or(0)
        .saturating_mul(NODE_SPAWN_OP_WEIGHT);
    worker.runtime.clock.record(
        clock::CounterFamily::Node,
        clock::NODE_BASE_OPS
            .saturating_mul(processed)
            .saturating_add(path_ops)
            .saturating_add(child_ops),
    );
}

fn build_interval_branch_children(
    col_id: column::Id,
    b: domain::Bounds,
    node: &store::NodeRecord,
    node_lb: &number::Rational,
    allocator: &mut store::WorkerNodeAllocator,
) -> Vec<store::NodeRecord> {
    let sum = i128::from(b.lower()).saturating_add(i128::from(b.upper()));
    let mid_i128 = sum.div_euclid(2);
    let below = i64::try_from(mid_i128)
        .unwrap_or(b.lower())
        .clamp(b.lower(), b.upper().saturating_sub(1));
    let next_depth = node.depth.saturating_add(1);
    let mut children = Vec::with_capacity(2);

    let mut down_deltas = node.deltas.clone();
    down_deltas.push(store::NodeBoundDelta::new(
        col_id,
        domain::Side::Upper,
        below,
    ));
    let down_id = allocator.next_id();
    let down_lin = node
        .lineage
        .child(down_id.to_space_node_id(u32::from(node.generation)));
    children.push(store::NodeRecord::new(
        down_id,
        node_lb.clone(),
        node.estimate,
        next_depth,
        node.generation,
        down_lin,
        down_deltas,
    ));

    if let Some(up_val) = below.checked_add(1) {
        let mut up_deltas = node.deltas.clone();
        up_deltas.push(store::NodeBoundDelta::new(
            col_id,
            domain::Side::Lower,
            up_val,
        ));
        let up_id = allocator.next_id();
        let up_lin = node
            .lineage
            .child(up_id.to_space_node_id(u32::from(node.generation)));
        children.push(store::NodeRecord::new(
            up_id,
            node_lb.clone(),
            node.estimate,
            next_depth,
            node.generation,
            up_lin,
            up_deltas,
        ));
    }

    children
}

fn round_clamped_i64(val: f64) -> i64 {
    if !val.is_finite() {
        return 0;
    }
    val.round().to_i64().unwrap_or_else(|| {
        if val.is_sign_negative() {
            i64::MIN
        } else {
            i64::MAX
        }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_core::space::node as space_node;
    use milp_exact::number;
    use milp_lp::structure;
    use milp_presolve::postsolve;

    use crate::config;
    use crate::node::{self, state, store};

    #[test]
    fn unified_node_step_solves_and_branches_root_node() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b.add_column(column::Column::binary().unwrap()).unwrap();
        b.row_domain(
            vec![(x, 2), (y, 2)],
            milp_core::domain::Range::AtLeast(1),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        let obj = b.objective(vec![(x, 3), (y, 5)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = Arc::new(b.build());
        let ps = Arc::new(postsolve::Postsolve::identity());
        let raw_struct = structure::Structure::new();
        let ctx = Arc::new(state::LevelContext::new(
            Arc::clone(&prob),
            prob,
            ps,
            &raw_struct,
            level::Id::new(0),
            Vec::new(),
        ));

        let cfg = config::EngineConfig::default();
        let mut worker = state::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg).unwrap();
        let mut shared = state::SharedState::new(ctx.problems.problem.columns().len(), &cfg);
        let mut root = store::NodeRecord::new(
            store::NodeId::ROOT,
            number::Rational::zero(),
            0.0,
            0,
            0,
            space_node::Lineage::default(),
            Vec::new(),
        );

        let spec = node::NodeRunSpec {
            ctx: &ctx,
            cfg: &cfg,
            shared: node::NodeSharedSlice {
                global_fixings: &shared.tree.global_fixings,
                incumbent_bound: None,
                parallel_workers: false,
            },
            limits: node::NodeRunLimits {
                chunked_slice: false,
                run_tree_cuts: false,
                effective_cut_families: 0,
                single_work_remaining: None,
            },
        };
        let mut tables = node::NodeSolveTables {
            pseudocosts: &mut shared.tree.pseudocosts,
            clauses: Some(&mut shared.cuts.conflict_clauses),
            cut_pool: Some(&mut shared.cuts.cut_pool),
            cancel: None,
        };
        let out = node::run_node_step(
            &spec,
            &mut root,
            &mut worker,
            &mut tables,
            |w, s, n, f, t| {
                let budget = w.policies.branch_scheduler.budget_for_depth(
                    &s.cfg.branch,
                    n.depth,
                    0,
                    0,
                    16_384,
                );
                let (children, _pruned_cand) =
                    node::branch_fractional_inline(s, n, f, w, t.pseudocosts, budget, None);
                Ok(node::FractionalResolution::Branched {
                    children,
                    incumbent: None,
                    emitted_cuts: Vec::new(),
                })
            },
        )
        .unwrap();

        match out.kind {
            node::NodeStepKind::FractionalResolved { resolution, .. } if matches!(*resolution, node::FractionalResolution::Branched { ref children, .. } if children.len() == 2) =>
                {}
            node::NodeStepKind::IntegralAccepted { .. } => {}
            _ => panic!("unexpected root node outcome"),
        }
    }
}
