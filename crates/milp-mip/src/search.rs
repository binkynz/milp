//! Deterministic branch-and-cut search kernel, node processing, branching, conflict learning,
//! and three-tier epoch state.
//!
//! Coordinates [`state::LevelContext`], [`state::SharedState`], and [`state::WorkerState`] over
//! [`node_store::NodeStore`], [`conflict::ConflictClauseStore`], and [`branch::BranchScheduler`].
//!
//! # References
//!
//! - A. H. Land, A. G. Doig (1960). An automatic method of solving discrete programming problems.
//!   Econometrica 28(3):497-520.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

pub mod branch;
pub mod conflict;
pub mod node_store;
pub mod state;

use std::collections::BTreeSet;
use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;
use thiserror::Error;

use milp_core::model::{column, level, problem};
use milp_core::space::point;
use milp_core::{domain, invariant};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, propagation, solver};

use crate::{candidate, config, telemetry};

const INTEGRALITY_EPS: f64 = 1e-6;

/// Errors raised by the search kernel when node LP or invariant contracts fail.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum SearchError {
    /// Underlying node LP error.
    #[error("node LP error: {0}")]
    NodeLp(#[from] lp_node::NodeError),
    /// Internal invariant fault.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

/// Terminal result of processing a single open [`node_store::NodeRecord`] on a worker.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum NodeProcessOutcome {
    /// Node closed by infeasibility, cutoff, or verified integral optimum.
    Fathomed {
        /// Optional newly verified incumbent discovered at this node.
        incumbent: Option<state::IncumbentState>,
        /// Optional exact dual lower bound reached before closing.
        dual_bound: Option<number::Rational>,
    },
    /// Node split into zero, one, or two open child nodes (already cutoff-filtered).
    Branched {
        /// Surviving child records to push into [`node_store::NodeStore`].
        children: Vec<node_store::NodeRecord>,
        /// Optional verified incumbent discovered during node evaluation.
        incumbent: Option<state::IncumbentState>,
        /// Exact dual lower bound proved at this node before branching.
        dual_bound: number::Rational,
    },
    /// Node processing paused cleanly mid-epoch (e.g. cancellation or slice budget).
    Paused(node_store::PausedTask),
}

/// Cohesive dispatch bundle passed to [`SearchKernel::process_node`].
#[non_exhaustive]
pub struct NodeDispatch<'a> {
    /// Active immutable level context.
    pub ctx: &'a state::LevelContext,
    /// Open search node record to evaluate.
    pub node: &'a node_store::NodeRecord,
    /// Best incumbent objective known at epoch start, if any.
    pub incumbent_bound: Option<&'a number::Rational>,
    /// Solver configuration.
    pub cfg: &'a config::EngineConfig,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> NodeDispatch<'a> {
    /// Creates a [`NodeDispatch`] for evaluating `node` under `ctx` and `cfg`.
    #[must_use]
    pub const fn new(
        ctx: &'a state::LevelContext,
        node: &'a node_store::NodeRecord,
        incumbent_bound: Option<&'a number::Rational>,
        cfg: &'a config::EngineConfig,
        cancel: Option<&'a AtomicBool>,
    ) -> Self {
        Self {
            ctx,
            node,
            incumbent_bound,
            cfg,
            cancel,
        }
    }
}

/// Deterministic branch-and-cut node processor.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchKernel;

impl SearchKernel {
    /// Creates a [`SearchKernel`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Processes `dispatch.node` on `worker` against `dispatch.ctx`, returning [`NodeProcessOutcome`].
    pub fn process_node(
        &self,
        dispatch: NodeDispatch<'_>,
        worker: &mut state::WorkerState,
        pseudocosts: &mut branch::PseudocostTable,
        clauses: &mut conflict::ConflictClauseStore,
    ) -> Result<NodeProcessOutcome, SearchError> {
        let lp_mark = worker.node_lp.mark();
        let trail_mark = worker.trail.mark();
        worker.node_lp.set_lineage(dispatch.node.lineage.clone());

        let result = self.process_node_inner(&dispatch, worker, pseudocosts, clauses);

        worker.trail.undo(trail_mark);
        let _ = worker.node_lp.undo(lp_mark);

        result
    }

    fn process_node_inner(
        &self,
        dispatch: &NodeDispatch<'_>,
        worker: &mut state::WorkerState,
        pseudocosts: &mut branch::PseudocostTable,
        clauses: &mut conflict::ConflictClauseStore,
    ) -> Result<NodeProcessOutcome, SearchError> {
        let ctx = dispatch.ctx;
        let node = dispatch.node;
        let incumbent_bound = dispatch.incumbent_bound;
        let cfg = dispatch.cfg;
        let cancel = dispatch.cancel;

        let mut frame = worker.clock.push_frame(cfg.work.epoch_slice.get());

        for delta in &node.deltas {
            if worker.trail.tighten(
                delta.column,
                delta.side,
                delta.value,
                node.depth,
                conflict::TrailReason::Branch,
                ctx.base_validity,
            ) == conflict::TightenOutcome::Empty
            {
                let elapsed = frame.finish();
                worker
                    .pending_telemetry
                    .record_phase(telemetry::Phase::PropagationConflict, elapsed);
                worker.pending_telemetry.nodes_processed =
                    worker.pending_telemetry.nodes_processed.saturating_add(1);
                worker.pending_telemetry.nodes_pruned =
                    worker.pending_telemetry.nodes_pruned.saturating_add(1);
                return Ok(NodeProcessOutcome::Fathomed {
                    incumbent: None,
                    dual_bound: None,
                });
            }
            if matches!(
                worker
                    .node_lp
                    .tighten(delta.column, delta.side, delta.value),
                Ok(solver::Tightened::Empty)
            ) {
                let _ = frame.finish();
                worker.pending_telemetry.nodes_processed =
                    worker.pending_telemetry.nodes_processed.saturating_add(1);
                worker.pending_telemetry.nodes_pruned =
                    worker.pending_telemetry.nodes_pruned.saturating_add(1);
                return Ok(NodeProcessOutcome::Fathomed {
                    incumbent: None,
                    dual_bound: None,
                });
            }
        }

        if state::propagate_activity_on(
            &mut worker.trail,
            &mut worker.node_lp,
            frame.clock_mut(),
            ctx,
            if node.depth == 0 {
                65_536
            } else if node.depth <= 12 {
                4_096
            } else {
                1_024
            },
            node.depth,
        ) == propagation::activity::PropagationVerdict::Empty
        {
            let _ = frame.finish();
            worker.pending_telemetry.nodes_processed =
                worker.pending_telemetry.nodes_processed.saturating_add(1);
            worker.pending_telemetry.nodes_pruned =
                worker.pending_telemetry.nodes_pruned.saturating_add(1);
            return Ok(NodeProcessOutcome::Fathomed {
                incumbent: None,
                dual_bound: None,
            });
        }

        let clause_conflict = if cfg.conflict.clauses.is_on() {
            match clauses.propagate(
                &mut worker.trail,
                ctx.active_level,
                Some(&node.lineage),
                node.depth,
                cfg.conflict.sweep_cap,
            ) {
                conflict::ClausePropagationOutcome::Conflict { clause, .. } => Some(clause),
                conflict::ClausePropagationOutcome::Holds { .. } => None,
            }
        } else {
            None
        };
        if let Some(clause) = clause_conflict {
            let _ = frame.finish();
            self.learn_from_clause(ctx, worker, node.depth, clause, clauses, pseudocosts);
            worker.pending_telemetry.nodes_processed =
                worker.pending_telemetry.nodes_processed.saturating_add(1);
            worker.pending_telemetry.nodes_pruned =
                worker.pending_telemetry.nodes_pruned.saturating_add(1);
            return Ok(NodeProcessOutcome::Fathomed {
                incumbent: None,
                dual_bound: None,
            });
        }

        if let Some(snap) = &node.basis {
            let _ = worker.node_lp.load_basis(snap);
        }

        let cutoff = incumbent_bound.and_then(|inc| ctx.cutoff_config.safe_lp_cutoff(inc));
        let mut req = lp_node::NodeSolveRequest::default();
        req.pivot_limit = solver::PivotLimit::new(cfg.lp.max_node_pivots.get());
        req.cutoff = cutoff;
        req.bound_policy = lp_node::BoundEvaluationPolicy::Each;

        let lp_before = frame.view().spent_raw();
        let outcome = worker
            .node_lp
            .solve_with_cancel(req, frame.clock_mut(), cancel)?;
        let lp_spent = frame.view().spent_raw().saturating_sub(lp_before);
        let _ = frame.finish();
        worker.pending_telemetry.record_node_lp(lp_spent);
        match outcome {
            lp_node::NodeOutcome::Infeasible { farkas } => {
                if let Some((_row, cols)) = conflict::ConflictAnalyzer::analyze_farkas(
                    &farkas,
                    &ctx.problem,
                    ctx.active_level,
                    &node.lineage,
                    usize::try_from(cfg.conflict.support_cap).unwrap_or(256),
                ) && !cols.is_empty()
                {
                    worker
                        .pending_pseudocosts
                        .conflict_bumps
                        .extend(cols.into_iter().map(|c| (c, 1.0)));
                    worker.pending_telemetry.conflicts_learned =
                        worker.pending_telemetry.conflicts_learned.saturating_add(1);
                }
                worker.pending_telemetry.nodes_processed =
                    worker.pending_telemetry.nodes_processed.saturating_add(1);
                worker.pending_telemetry.nodes_pruned =
                    worker.pending_telemetry.nodes_pruned.saturating_add(1);

                Ok(NodeProcessOutcome::Fathomed {
                    incumbent: None,
                    dual_bound: None,
                })
            }
            lp_node::NodeOutcome::Cutoff { safe_bound, .. } => {
                worker.pending_telemetry.nodes_processed =
                    worker.pending_telemetry.nodes_processed.saturating_add(1);
                worker.pending_telemetry.nodes_pruned =
                    worker.pending_telemetry.nodes_pruned.saturating_add(1);
                let tightened = ctx.cutoff_config.bound_from_safe(&safe_bound);

                Ok(NodeProcessOutcome::Fathomed {
                    incumbent: None,
                    dual_bound: Some(tightened),
                })
            }
            lp_node::NodeOutcome::Unsolved {
                cause, safe_bound, ..
            } => {
                let lb = safe_bound
                    .map(|b| {
                        ctx.cutoff_config
                            .bound_from_safe(&b)
                            .max(node.lower_bound.clone())
                    })
                    .unwrap_or_else(|| node.lower_bound.clone());
                if cause == lp_node::NodeUnsolvedCause::Cancelled {
                    return Ok(NodeProcessOutcome::Paused(node_store::PausedTask::new(
                        worker.worker_id,
                        node.id,
                        lb,
                        node.depth,
                        node.generation,
                        node_store::PausedTaskKind::NodeLp,
                    )));
                }
                if let Some(children) = fallback_branch_children(
                    &ctx.problem,
                    &worker.trail,
                    node,
                    &lb,
                    &mut worker.node_allocator,
                ) {
                    worker.pending_telemetry.nodes_processed =
                        worker.pending_telemetry.nodes_processed.saturating_add(1);
                    worker.pending_telemetry.nodes_branched =
                        worker.pending_telemetry.nodes_branched.saturating_add(1);
                    return Ok(NodeProcessOutcome::Branched {
                        children,
                        incumbent: None,
                        dual_bound: lb,
                    });
                }
                Ok(NodeProcessOutcome::Paused(node_store::PausedTask::new(
                    worker.worker_id,
                    node.id,
                    lb,
                    node.depth,
                    node.generation,
                    node_store::PausedTaskKind::NodeLp,
                )))
            }
            lp_node::NodeOutcome::Optimal {
                objective_approx,
                safe_bound,
                primals_approx,
                ..
            } => {
                let node_lb = safe_bound
                    .map(|b| {
                        ctx.cutoff_config
                            .bound_from_safe(&b)
                            .max(node.lower_bound.clone())
                    })
                    .unwrap_or_else(|| node.lower_bound.clone());
                if let Some(inc_ub) = incumbent_bound {
                    let dominated = match ctx.cutoff_config.position {
                        level::Position::Earlier => node_lb >= *inc_ub,
                        level::Position::Last => {
                            node_lb > *inc_ub
                                || (node_lb == *inc_ub && ctx.problem.tie().entries().is_empty())
                        }
                    };
                    if dominated {
                        worker.pending_telemetry.nodes_processed =
                            worker.pending_telemetry.nodes_processed.saturating_add(1);
                        worker.pending_telemetry.nodes_pruned =
                            worker.pending_telemetry.nodes_pruned.saturating_add(1);
                        return Ok(NodeProcessOutcome::Fathomed {
                            incumbent: None,
                            dual_bound: Some(node_lb),
                        });
                    }
                }

                let cands = {
                    let frac_ppm = compute_fractionality_ppm(&ctx.problem, &primals_approx);
                    worker.pending_telemetry.record_fractionality_ppm(frac_ppm);
                    if let Some(iter) = worker.node_lp.iterate() {
                        Some(worker.branch_scheduler.collect_candidates(
                            &ctx.problem,
                            &iter,
                            &worker.trail,
                        ))
                    } else {
                        None
                    }
                };
                let Some(cands) = cands else {
                    if let Some(children) = fallback_branch_children(
                        &ctx.problem,
                        &worker.trail,
                        node,
                        &node_lb,
                        &mut worker.node_allocator,
                    ) {
                        worker.pending_telemetry.nodes_processed =
                            worker.pending_telemetry.nodes_processed.saturating_add(1);
                        worker.pending_telemetry.nodes_branched =
                            worker.pending_telemetry.nodes_branched.saturating_add(1);
                        return Ok(NodeProcessOutcome::Branched {
                            children,
                            incumbent: None,
                            dual_bound: node_lb,
                        });
                    }
                    return Ok(NodeProcessOutcome::Paused(node_store::PausedTask::new(
                        worker.worker_id,
                        node.id,
                        node_lb,
                        node.depth,
                        node.generation,
                        node_store::PausedTaskKind::NodeLp,
                    )));
                };

                if cands.is_empty() {
                    let int_vals: Vec<i64> = ctx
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
                    let ev = candidate::CandidateEvaluator::new();
                    let mut eval_ctx = candidate::EvaluationContext::new(
                        &ctx.original_problem,
                        &ctx.postsolve,
                        ctx.active_level,
                    )
                    .with_held(&ctx.held_limits)
                    .with_cancel(cancel);
                    if let (Some(rm), Some(rs)) = (&ctx.raw_model, &ctx.rescale) {
                        eval_ctx = eval_ctx.with_raw(rm, rs);
                    }
                    let eval_out = ev.evaluate(
                        &eval_ctx,
                        candidate::CandidatePoint::ReducedIntegral(point::Point::new(int_vals)),
                        &mut worker.clock,
                    );
                    if let candidate::EvaluationOutcome::Rejected {
                        reason: candidate::RejectionReason::Cancelled,
                        ..
                    } = eval_out
                    {
                        return Ok(NodeProcessOutcome::Paused(node_store::PausedTask::new(
                            worker.worker_id,
                            node.id,
                            node_lb,
                            node.depth,
                            node.generation,
                            node_store::PausedTaskKind::NodeLp,
                        )));
                    }
                    let acc = match eval_out {
                        candidate::EvaluationOutcome::Accepted { candidate, .. } => Some(
                            state::IncumbentState::from_accepted(&ctx.original_problem, candidate),
                        ),
                        candidate::EvaluationOutcome::Rejected { .. } => None,
                    };
                    if let Some(children) = tie_branch_children(
                        &ctx.problem,
                        &worker.trail,
                        node,
                        &node_lb,
                        ctx.cutoff_config.position,
                        incumbent_bound,
                        &mut worker.node_allocator,
                    ) {
                        worker.pending_telemetry.nodes_processed =
                            worker.pending_telemetry.nodes_processed.saturating_add(1);
                        worker.pending_telemetry.nodes_branched =
                            worker.pending_telemetry.nodes_branched.saturating_add(1);
                        return Ok(NodeProcessOutcome::Branched {
                            children,
                            incumbent: acc,
                            dual_bound: node_lb,
                        });
                    }
                    worker.pending_telemetry.nodes_processed =
                        worker.pending_telemetry.nodes_processed.saturating_add(1);
                    worker.pending_telemetry.nodes_pruned =
                        worker.pending_telemetry.nodes_pruned.saturating_add(1);
                    return Ok(NodeProcessOutcome::Fathomed {
                        incumbent: acc,
                        dual_bound: Some(node_lb),
                    });
                }

                let parent_basis = worker.node_lp.save_basis(basis::WeightRetention::Keep);
                let rel_ppm =
                    pseudocosts.reliable_fraction_ppm(&ctx.problem, cfg.branch.reliability.get());
                let sb_ticks = worker
                    .pending_telemetry
                    .phase_raw
                    .get(telemetry::Phase::StrongBranching.index())
                    .copied()
                    .unwrap_or(0);
                let eff_lp = worker
                    .pending_telemetry
                    .node_lp_raw
                    .saturating_add(cfg.heur.lp_floor);
                let budget = worker.branch_scheduler.budget_for_depth(
                    &cfg.branch,
                    node.depth,
                    rel_ppm,
                    sb_ticks,
                    eff_lp,
                );
                let sb_before = worker.clock.spent_raw();
                let branch_req = branch::BranchRequest::new(
                    &cfg.branch,
                    objective_approx,
                    ctx.active_level,
                    &node.lineage,
                    budget,
                )
                .with_parent_basis(Some(&parent_basis))
                .with_cutoff_and_cancel(cutoff, cancel);
                let (choice, probes) = worker.branch_scheduler.select_branch_counted(
                    &mut worker.node_lp,
                    &cands,
                    &branch_req,
                    pseudocosts,
                    &mut worker.clock,
                );
                let sb_spent = worker.clock.spent_raw().saturating_sub(sb_before);
                worker
                    .pending_telemetry
                    .record_phase(telemetry::Phase::StrongBranching, sb_spent);
                worker.pending_telemetry.strong_probes = worker
                    .pending_telemetry
                    .strong_probes
                    .saturating_add(probes);

                worker.pending_telemetry.nodes_processed =
                    worker.pending_telemetry.nodes_processed.saturating_add(1);

                match choice {
                    None | Some(branch::BranchChoice::Prune) => {
                        worker.pending_telemetry.nodes_pruned =
                            worker.pending_telemetry.nodes_pruned.saturating_add(1);
                        Ok(NodeProcessOutcome::Fathomed {
                            incumbent: None,
                            dual_bound: Some(node_lb),
                        })
                    }
                    Some(branch::BranchChoice::Fix(fixes)) => {
                        let mut deltas = node.deltas.clone();
                        for f in fixes {
                            deltas.push(node_store::NodeBoundDelta::new(f.column, f.side, f.value));
                        }
                        let child_id = worker.node_allocator.next_id();
                        let child_lineage = node
                            .lineage
                            .child(child_id.to_space_node_id(u32::from(node.generation)));
                        let child = node_store::NodeRecord::new(
                            child_id,
                            node_lb.clone(),
                            objective_approx,
                            node.depth.saturating_add(1),
                            node.generation,
                            child_lineage,
                            deltas,
                        )
                        .with_basis(Some(parent_basis));
                        worker.pending_telemetry.nodes_branched =
                            worker.pending_telemetry.nodes_branched.saturating_add(1);

                        Ok(NodeProcessOutcome::Branched {
                            children: vec![child],
                            incumbent: None,
                            dual_bound: node_lb,
                        })
                    }
                    Some(branch::BranchChoice::Branch {
                        candidate,
                        down_bound,
                        up_bound,
                    }) => {
                        let mut children = Vec::with_capacity(2);
                        let next_depth = node.depth.saturating_add(1);

                        let down_lb = down_bound
                            .map(|b| ctx.cutoff_config.bound_from_safe(&b).max(node_lb.clone()))
                            .unwrap_or_else(|| node_lb.clone());
                        let mut down_deltas = node.deltas.clone();
                        down_deltas.push(node_store::NodeBoundDelta::new(
                            candidate.column,
                            domain::Side::Upper,
                            candidate.below,
                        ));
                        let down_id = worker.node_allocator.next_id();
                        let down_lineage = node
                            .lineage
                            .child(down_id.to_space_node_id(u32::from(node.generation)));
                        let est_down = objective_approx
                            + pseudocosts.estimate(
                                candidate.column,
                                branch::BranchDirection::Down,
                                candidate.dist_down,
                            );
                        children.push(
                            node_store::NodeRecord::new(
                                down_id,
                                down_lb,
                                est_down,
                                next_depth,
                                node.generation,
                                down_lineage,
                                down_deltas,
                            )
                            .with_basis(Some(parent_basis.clone())),
                        );

                        if let Some(up_val) = candidate.below.checked_add(1) {
                            let up_lb = up_bound
                                .map(|b| ctx.cutoff_config.bound_from_safe(&b).max(node_lb.clone()))
                                .unwrap_or_else(|| node_lb.clone());
                            let mut up_deltas = node.deltas.clone();
                            up_deltas.push(node_store::NodeBoundDelta::new(
                                candidate.column,
                                domain::Side::Lower,
                                up_val,
                            ));
                            let up_id = worker.node_allocator.next_id();
                            let up_lineage = node
                                .lineage
                                .child(up_id.to_space_node_id(u32::from(node.generation)));
                            let est_up = objective_approx
                                + pseudocosts.estimate(
                                    candidate.column,
                                    branch::BranchDirection::Up,
                                    candidate.dist_up,
                                );
                            children.push(
                                node_store::NodeRecord::new(
                                    up_id,
                                    up_lb,
                                    est_up,
                                    next_depth,
                                    node.generation,
                                    up_lineage,
                                    up_deltas,
                                )
                                .with_basis(Some(parent_basis)),
                            );
                        }

                        worker.pending_telemetry.nodes_branched =
                            worker.pending_telemetry.nodes_branched.saturating_add(1);

                        Ok(NodeProcessOutcome::Branched {
                            children,
                            incumbent: None,
                            dual_bound: node_lb,
                        })
                    }
                }
            }
            _ => {
                if let Some(children) = fallback_branch_children(
                    &ctx.problem,
                    &worker.trail,
                    node,
                    &node.lower_bound,
                    &mut worker.node_allocator,
                ) {
                    worker.pending_telemetry.nodes_processed =
                        worker.pending_telemetry.nodes_processed.saturating_add(1);
                    worker.pending_telemetry.nodes_branched =
                        worker.pending_telemetry.nodes_branched.saturating_add(1);
                    Ok(NodeProcessOutcome::Branched {
                        children,
                        incumbent: None,
                        dual_bound: node.lower_bound.clone(),
                    })
                } else {
                    Ok(NodeProcessOutcome::Paused(node_store::PausedTask::new(
                        worker.worker_id,
                        node.id,
                        node.lower_bound.clone(),
                        node.depth,
                        node.generation,
                        node_store::PausedTaskKind::NodeLp,
                    )))
                }
            }
        }
    }

    fn learn_from_clause(
        &self,
        ctx: &state::LevelContext,
        worker: &mut state::WorkerState,
        depth: u32,
        clause_id: conflict::ClauseId,
        clauses: &mut conflict::ConflictClauseStore,
        pseudocosts: &mut branch::PseudocostTable,
    ) {
        let res = conflict::ConflictAnalyzer::resolve_1uip(
            &ctx.problem,
            &worker.trail,
            conflict::ConflictSeed::Clause(clause_id),
            depth,
            ctx.active_level,
            clauses,
            &BTreeSet::new(),
        );
        if !res.learned_columns.is_empty() {
            pseudocosts.step_conflict_decay();
            for col in res.learned_columns {
                pseudocosts.bump_conflict(col, 1.0);
            }
            worker.pending_telemetry.conflicts_learned =
                worker.pending_telemetry.conflicts_learned.saturating_add(1);
        }
    }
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

pub(crate) fn tie_branch_children(
    problem: &problem::MipProblem,
    trail: &conflict::DomainTrail,
    node: &node_store::NodeRecord,
    node_lb: &number::Rational,
    cutoff_pos: level::Position,
    incumbent_bound: Option<&number::Rational>,
    allocator: &mut node_store::WorkerNodeAllocator,
) -> Option<Vec<node_store::NodeRecord>> {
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

fn fallback_branch_children(
    problem: &problem::MipProblem,
    trail: &conflict::DomainTrail,
    node: &node_store::NodeRecord,
    node_lb: &number::Rational,
    allocator: &mut node_store::WorkerNodeAllocator,
) -> Option<Vec<node_store::NodeRecord>> {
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

fn build_interval_branch_children(
    col_id: column::Id,
    b: domain::Bounds,
    node: &node_store::NodeRecord,
    node_lb: &number::Rational,
    allocator: &mut node_store::WorkerNodeAllocator,
) -> Vec<node_store::NodeRecord> {
    let sum = i128::from(b.lower()).saturating_add(i128::from(b.upper()));
    let mid_i128 = sum.div_euclid(2);
    let below = i64::try_from(mid_i128)
        .unwrap_or(b.lower())
        .clamp(b.lower(), b.upper().saturating_sub(1));
    let next_depth = node.depth.saturating_add(1);
    let mut children = Vec::with_capacity(2);

    let mut down_deltas = node.deltas.clone();
    down_deltas.push(node_store::NodeBoundDelta::new(
        col_id,
        domain::Side::Upper,
        below,
    ));
    let down_id = allocator.next_id();
    let down_lin = node
        .lineage
        .child(down_id.to_space_node_id(u32::from(node.generation)));
    children.push(node_store::NodeRecord::new(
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
        up_deltas.push(node_store::NodeBoundDelta::new(
            col_id,
            domain::Side::Lower,
            up_val,
        ));
        let up_id = allocator.next_id();
        let up_lin = node
            .lineage
            .child(up_id.to_space_node_id(u32::from(node.generation)));
        children.push(node_store::NodeRecord::new(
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

fn compute_fractionality_ppm(problem: &problem::MipProblem, primals: &[f64]) -> u64 {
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

    frac.saturating_mul(telemetry::PPM_SCALE) / total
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
    use crate::search::{self, conflict, node_store, state};

    #[test]
    fn search_kernel_solves_and_branches_root_node() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b.add_column(column::Column::binary().unwrap()).unwrap();
        b.add_row(row::Row::at_most(
            vec![(x, 2), (y, 2)],
            3,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = b.objective(vec![(x, -3), (y, -2)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = Arc::new(b.build());

        let ctx = state::LevelContext::new(
            Arc::clone(&problem),
            Arc::clone(&problem),
            Arc::new(postsolve::Postsolve::identity()),
            &structure::Structure::new(),
            level::Id::new(0),
            Vec::new(),
        );
        let cfg = config::EngineConfig::default();
        let mut worker = state::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cfg).unwrap();
        let mut shared = state::SharedState::new(2, &cfg);

        let root = node_store::NodeRecord::new(
            node_store::NodeId::ROOT,
            number::Rational::from(-10),
            -10.0,
            0,
            0,
            space_node::Lineage::default(),
            Vec::new(),
        );
        shared.node_store.push_frontier(root, &cfg.memory);

        let kernel = search::SearchKernel::new();
        let popped = shared.node_store.pop_next(&cfg.memory).unwrap();
        let inc_bound = shared.incumbent_objective().cloned();
        let dispatch = search::NodeDispatch::new(&ctx, &popped, inc_bound.as_ref(), &cfg, None);
        let out = kernel
            .process_node(
                dispatch,
                &mut worker,
                &mut shared.pseudocosts,
                &mut shared.conflict_clauses,
            )
            .unwrap();

        assert!(matches!(
            out,
            search::NodeProcessOutcome::Branched { ref children, .. } if children.len() == 2
        ));
        let _ = conflict::DEFAULT_MAX_CLAUSES;
    }
}
