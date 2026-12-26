//! Fractional-candidate collection and node handling after an optimal LP solve.

use std::borrow::Cow;
use std::ops::ControlFlow;

use milp_core::clock;
use milp_core::problem::objective;
use milp_exact::number;
use milp_model::kernel::{cert_policy, metrics};
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;

use super::learning;
use super::step;
use crate::branch::{self, eval, probe, select, spawn, store, trail};

pub(super) fn fill_optimal_candidates(
    spec: &super::NodeRunSpec<'_>,
    worker: &mut super::WorkerState,
    primals: &[f64],
    out: &mut Vec<branch::BranchCandidate>,
) {
    // Candidate collection needs only the <= m basic columns when rows < cols because nonbasics
    // at an optimal simplex vertex sit at exact integer bounds.
    let num_rows = worker.relaxation.lp.basic_row_count();
    let num_cols = spec.ctx.problems.problem.columns().len();
    if worker.relaxation.lp.has_settled_basis() && num_rows < num_cols {
        eval::candidates::fill_fractional_candidates_basic_dense(
            &spec.ctx.problems.problem,
            &worker.relaxation.trail,
            primals,
            eval::candidates::DenseCandidateScores {
                conflict_scores: &worker.policies.conflict_scores,
                conflict_max: worker.policies.conflict_max,
                inference_gains: &[],
            },
            worker.relaxation.lp.basic_mip_columns(),
            out,
        );
        worker
            .runtime
            .clock
            .record_scan(num_rows.saturating_add(out.len()));
        #[cfg(debug_assertions)]
        if num_cols <= 4_096 {
            debug_assert_eq!(
                *out,
                eval::candidates::collect_fractional_candidates_dense(
                    &spec.ctx.problems.problem,
                    &worker.relaxation.trail,
                    primals,
                    &worker.policies.conflict_scores,
                    worker.policies.conflict_max,
                    &[],
                )
            );
        }
    } else {
        worker.runtime.clock.record_scan(num_cols);
        eval::candidates::fill_fractional_candidates_dense(
            &spec.ctx.problems.problem,
            &worker.relaxation.trail,
            primals,
            &worker.policies.conflict_scores,
            worker.policies.conflict_max,
            &[],
            out,
        );
    }
    learning::populate_inference_gains(
        out,
        &spec.ctx.problems.kernel_model,
        &spec.ctx.problems.structure,
        &worker.policies.inference_scores,
        worker.policies.inference_max,
        &mut worker.scratch.struct_links,
        &mut worker.runtime.clock,
    );
}

pub(super) fn handle_optimal_node(
    spec: &super::NodeRunSpec<'_>,
    node: &mut store::StoredNode,
    worker: &mut super::WorkerState,
    tables: &mut super::NodeStepTables<'_>,
    view: (
        f64,
        Option<number::Rational>,
        eval::LeafClosureProof,
        &[f64],
        Option<i64>,
    ),
    (resolve_pass, step_start_sub): (usize, u64),
    artifacts: &mut step::StepArtifacts,
) -> Result<step::OptimalDisposition, branch::BranchError> {
    let (objective_approx, node_lb, own_lower_proven, primals, lp_cutoff) = view;
    let relax = NodeRelaxation {
        objective_approx,
        node_lb,
        own_lower_proven,
        primals: Cow::Borrowed(primals),
        lp_cutoff,
        resolve_pass,
        step_start_sub,
    };
    let mut cands = std::mem::take(&mut worker.scratch.candidates);
    let res =
        handle_optimal_node_with_cands(spec, node, worker, tables, relax, artifacts, &mut cands);
    cands.clear();
    worker.scratch.candidates = cands;
    res
}

/// Latest optimal relaxation of the node, refreshed when a strict re-solve replaces it.
struct NodeRelaxation<'a> {
    objective_approx: f64,
    node_lb: Option<number::Rational>,
    own_lower_proven: eval::LeafClosureProof,
    primals: Cow<'a, [f64]>,
    lp_cutoff: Option<i64>,
    resolve_pass: usize,
    step_start_sub: u64,
}

impl NodeRelaxation<'_> {
    fn integral_request<'a>(
        &'a self,
        spec: &super::NodeRunSpec<'a>,
        node: &'a store::StoredNode,
        lp_policy: policy::LpBridgePolicy,
        cancel: Option<&'a clock::CancelToken>,
    ) -> eval::IntegralNodeRequest<'a> {
        eval::IntegralNodeRequest {
            ctx: spec.ctx,
            node,
            lp_policy,
            incumbent_bound: spec.incumbent_bound,
            incumbent_rank: spec.incumbent_rank,
            held_limits: spec.held_limits,
            node_lower: self.node_lb.as_ref(),
            own_lower_proven: self.own_lower_proven,
            objective_approx: self.objective_approx,
            cancel,
        }
    }
}

fn finished(kind: super::NodeStepKind) -> step::OptimalDisposition {
    step::OptimalDisposition::Finished(Box::new(kind))
}

/// Settles an integral relaxation point or branches a fractional one, collecting the fractional
/// candidates in the borrowed scratch buffer `cands`.
fn handle_optimal_node_with_cands(
    spec: &super::NodeRunSpec<'_>,
    node: &mut store::StoredNode,
    worker: &mut super::WorkerState,
    tables: &mut super::NodeStepTables<'_>,
    mut relax: NodeRelaxation<'_>,
    artifacts: &mut step::StepArtifacts,
    cands: &mut Vec<branch::BranchCandidate>,
) -> Result<step::OptimalDisposition, branch::BranchError> {
    worker.sync_pending_conflicts_to_steering();
    fill_optimal_candidates(spec, worker, &relax.primals, cands);

    if cands.is_empty()
        && let Some(kind) =
            settle_integral_node(spec, node, worker, tables, &mut relax, artifacts, cands)?
    {
        return Ok(finished(kind));
    }

    let (sel_out, proof_bounds) =
        match select_branching(spec, node, worker, tables, &mut relax, cands)? {
            ControlFlow::Continue(selected) => selected,
            ControlFlow::Break(kind) => return Ok(finished(*kind)),
        };
    match sel_out {
        select::LpSelectOutcome::PruneNode { reason } => Ok(finished(match reason {
            branch::PruneReason::ObjectiveCutoff => super::NodeStepKind::ClosedCutoff,
            _ => super::NodeStepKind::ClosedInfeasible,
        })),
        select::LpSelectOutcome::TightenedResolve(fixings) => {
            node.bound.lower = node
                .bound
                .lower
                .clone()
                .max(relax.node_lb)
                .max(proof_bounds.lifted_node_lb);
            apply_probe_fixings(node, worker, &fixings);
            Ok(step::OptimalDisposition::ResolveAgain)
        }
        select::LpSelectOutcome::Branch(step) => Ok(finished(spawn_selected_children(
            spec,
            node,
            worker,
            relax,
            (&step, proof_bounds),
            artifacts.pre_cut_basis.take(),
            cands,
        ))),
    }
}

/// Evaluates a relaxation point without fractional candidates.
///
/// Returns `None` when a strict re-solve refilled `cands`, so the node still has to branch.
fn settle_integral_node(
    spec: &super::NodeRunSpec<'_>,
    node: &store::StoredNode,
    worker: &mut super::WorkerState,
    tables: &mut super::NodeStepTables<'_>,
    relax: &mut NodeRelaxation<'_>,
    artifacts: &mut step::StepArtifacts,
    cands: &mut Vec<branch::BranchCandidate>,
) -> Result<Option<super::NodeStepKind>, branch::BranchError> {
    let int_req = relax.integral_request(spec, node, worker.policies.mip.lp_bridge, tables.cancel);
    let disp = eval::integral::evaluate_integral_node_with_scratch(
        int_req,
        &relax.primals,
        eval::integral::IntegralNodeRuntime {
            trail: &worker.relaxation.trail,
            lp: &mut worker.relaxation.lp,
            cut_pool: tables.cut_pool.as_deref_mut(),
            node_allocator: &mut worker.runtime.node_allocator,
            scratch: &mut worker.scratch.integral,
            clock: &mut worker.runtime.clock,
        },
    )?;
    let kind = match disp {
        eval::IntegralNodeDisposition::Accepted {
            incumbent,
            mut children,
            closure_proof,
        } => {
            // Closing without a dual proof would drop every other integer assignment here.
            if children.is_empty()
                && closure_proof == eval::LeafClosureProof::Unproved
                && let Some(split) = fallback_children(int_req, &relax.primals, worker)?
            {
                children = split;
            }
            super::NodeStepKind::IntegralAccepted {
                incumbent: *incumbent,
                children,
                closure_proof,
            }
        }
        eval::IntegralNodeDisposition::LazyReenqueue {
            child,
            applied_cut_refs,
            emitted_cuts,
        } => {
            artifacts.applied_cut_refs.extend(applied_cut_refs);
            artifacts.emitted_cuts.extend(emitted_cuts);
            super::NodeStepKind::LazyReenqueue { child: *child }
        }
        eval::IntegralNodeDisposition::Paused {
            cancelled,
            resume_basis,
        } => {
            // A completion with a resume basis makes progress on the next visit, so it
            // pauses. An undecided completion without one is split by fallback branching
            // when an integer column is still unfixed; otherwise it pauses rather than
            // closing a subtree that was never proven empty.
            let split = if cancelled || resume_basis.is_some() {
                None
            } else {
                fallback_children(int_req, &relax.primals, worker)?
            };
            match split {
                Some(children) => super::NodeStepKind::Branched { children },
                None => learning::build_paused_step_kind(
                    node,
                    worker,
                    relax.node_lb.as_ref(),
                    resume_basis,
                ),
            }
        }
        eval::IntegralNodeDisposition::Infeasible => super::NodeStepKind::ClosedInfeasible,
        eval::IntegralNodeDisposition::CutoffRejected { closure_proof } => {
            super::NodeStepKind::IntegralRejected { closure_proof }
        }
        eval::IntegralNodeDisposition::Rejected => {
            return settle_rejected_integral(spec, node, worker, tables.cancel, relax, cands);
        }
    };

    Ok(Some(kind))
}

/// Children of the fallback split of an LP-integral point that exact checks could not settle.
fn fallback_children(
    req: eval::IntegralNodeRequest<'_>,
    primals: &[f64],
    worker: &mut super::WorkerState,
) -> Result<Option<Vec<store::StoredNode>>, branch::BranchError> {
    let split = eval::fallback_branch_rejected_integral(
        req,
        primals,
        &worker.relaxation.trail,
        &mut worker.relaxation.lp,
        &mut worker.runtime.node_allocator,
        &mut worker.runtime.clock,
    )?;

    Ok(split.map(|(_, children)| children))
}

/// Re-solves a rejected integral point once with strict tolerances, then falls back to splitting
/// the node unless the re-solve closed it or exposed fractional candidates.
fn settle_rejected_integral(
    spec: &super::NodeRunSpec<'_>,
    node: &store::StoredNode,
    worker: &mut super::WorkerState,
    cancel: Option<&clock::CancelToken>,
    relax: &mut NodeRelaxation<'_>,
    cands: &mut Vec<branch::BranchCandidate>,
) -> Result<Option<super::NodeStepKind>, branch::BranchError> {
    if relax.resolve_pass == 0
        && spec.ctx.problems.kernel_model.indicators().is_empty()
        && !clock::CancelToken::any_cancelled(cancel)
        && !worker.runtime.clock.is_frame_expired()
        && learning::node_stop_remaining(
            relax.step_start_sub,
            spec.stop_sub_ticks,
            &worker.runtime.clock,
        ) != Some(0)
        && let Some(kind) = resolve_strict(spec, worker, cancel, relax, cands)?
    {
        return Ok(Some(kind));
    }
    if !cands.is_empty() {
        return Ok(None);
    }

    let fb_req = relax.integral_request(spec, node, worker.policies.mip.lp_bridge, cancel);
    let kind = match fallback_children(fb_req, &relax.primals, worker)? {
        Some(children) => super::NodeStepKind::Branched { children },
        None => super::NodeStepKind::IntegralRejected {
            closure_proof: eval::LeafClosureProof::Unproved,
        },
    };

    Ok(Some(kind))
}

/// Re-solves the node LP with strict tolerances, refreshing `relax` and `cands` from a new
/// optimum; returns the closing outcome when the re-solve proves one.
fn resolve_strict(
    spec: &super::NodeRunSpec<'_>,
    worker: &mut super::WorkerState,
    cancel: Option<&clock::CancelToken>,
    relax: &mut NodeRelaxation<'_>,
    cands: &mut Vec<branch::BranchCandidate>,
) -> Result<Option<super::NodeStepKind>, branch::BranchError> {
    let strict_t0 = worker.runtime.clock.spent_sub_ticks();
    let strict_req = session::LpRequest::from_policy(&worker.policies.mip.lp_bridge)
        .with_cutoff(relax.lp_cutoff);
    let strict_out =
        worker
            .relaxation
            .lp
            .solve_warm_strict(strict_req, cancel, &mut worker.runtime.clock)?;
    let strict_delta = worker
        .runtime
        .clock
        .spent_sub_ticks()
        .saturating_sub(strict_t0);
    let pending = &mut worker.pending.metrics;
    pending.lp_solves = pending.lp_solves.saturating_add(1);
    pending.simplex_pivots = pending
        .simplex_pivots
        .saturating_add(worker.relaxation.lp.last_solve_pivots());
    pending.add_phase_sub_ticks(metrics::Phase::NodeLp, strict_delta);
    pending.node_lp_sub_ticks = pending.node_lp_sub_ticks.saturating_add(strict_delta);

    match strict_out {
        session::LpOutcome::Infeasible { verified: true, .. } => {
            Ok(Some(super::NodeStepKind::ClosedInfeasible))
        }
        session::LpOutcome::Cutoff { .. } => Ok(Some(super::NodeStepKind::ClosedCutoff)),
        session::LpOutcome::Optimal {
            objective_approx,
            safe_bound,
            primal,
            ..
        } => {
            let own_lb = safe_bound.map(|sb| spec.ctx.objective.bound_from_safe(sb.value()));
            relax.node_lb = relax.node_lb.take().max(own_lb);
            if step::is_node_bound_dominated(spec, relax.node_lb.as_ref()) {
                return Ok(Some(super::NodeStepKind::ClosedDominated));
            }
            relax.objective_approx = objective_approx;
            relax.primals = Cow::Owned(primal);
            fill_optimal_candidates(spec, worker, &relax.primals, cands);
            Ok(None)
        }
        _ => Ok(None),
    }
}

/// Incumbent that probe bounds may prune against, or `None` without one or when a certificate
/// has to justify every prune.
fn dominance_target<'a>(
    spec: &super::NodeRunSpec<'a>,
    emit_vipr_certificate: bool,
) -> Option<select::DominanceTarget<'a>> {
    if emit_vipr_certificate {
        return None;
    }
    let incumbent = spec.incumbent_bound?;
    let tie_pruning = if spec.ctx.objective.position == objective::Position::Last
        && spec.ctx.problems.problem.tie().entries().is_empty()
        && spec.incumbent_rank.is_none()
    {
        select::TiePruning::Allowed
    } else {
        select::TiePruning::Forbidden
    };

    Some(select::DominanceTarget {
        incumbent,
        tie_pruning,
    })
}

/// Branching decision and the dual bounds its probes proved, or the outcome that paused the node.
type Selection = ControlFlow<
    Box<super::NodeStepKind>,
    (select::LpSelectOutcome, select::StrongBranchProofBounds),
>;

/// Selects a branching variable among `cands` by strong branching within the node's stop.
fn select_branching(
    spec: &super::NodeRunSpec<'_>,
    node: &store::StoredNode,
    worker: &mut super::WorkerState,
    tables: &mut super::NodeStepTables<'_>,
    relax: &mut NodeRelaxation<'_>,
    cands: &[branch::BranchCandidate],
) -> Result<Selection, branch::BranchError> {
    let br_before = worker.runtime.clock.spent_sub_ticks();
    let combined_metrics = learning::branch_metrics(spec.metrics, &worker.pending.metrics);
    let cert_pol = cert_policy::CertificationPolicy::from_policy(worker.policies.mip.cert);
    let active_workers = match spec.topology {
        super::ExecutionTopology::SingleWorker => 1,
        super::ExecutionTopology::Parallel => {
            usize::from(worker.policies.mip.execution.workers.get())
        }
    };
    worker
        .policies
        .branch_selector
        .set_active_workers(active_workers);
    let sel_stop = learning::node_stop_remaining(
        relax.step_start_sub,
        spec.stop_sub_ticks,
        &worker.runtime.clock,
    );
    if sel_stop == Some(0) {
        return Ok(ControlFlow::Break(Box::new(
            learning::build_paused_step_kind(node, worker, relax.node_lb.as_ref(), None),
        )));
    }

    let mut select_rt = select::LpSelectRuntime {
        lp: &mut worker.relaxation.lp,
        trail: &mut worker.relaxation.trail,
        learn_ctx: tables
            .clauses
            .as_deref_mut()
            .map(|clauses| probe::ProbeLearnContext {
                spec: (spec.ctx, node, worker.policies.mip),
                clauses,
                metrics: &mut worker.pending.metrics,
                pseudocosts: &mut worker.pending.pseudocosts,
                learned_clauses: &mut worker.pending.learned_clauses,
                closes: &mut worker.pending.closes.probe_arms,
            }),
        dominance: dominance_target(spec, cert_pol.emit_vipr_certificate),
        proof_bounds: select::StrongBranchProofBounds::default(),
    };
    let sel_input = branch::BranchInput {
        node_id: node.id,
        depth: node.tree.depth,
        policy: &worker.policies.mip.branch,
        candidates: cands,
        metrics: &combined_metrics,
    };
    let sel_ctx = select::LpSelectContext::new(
        relax.objective_approx,
        relax.lp_cutoff,
        spec.ctx.objective.offset,
    )
    .with_objective(spec.ctx.objective)
    .with_resolve_pass(relax.resolve_pass);
    let selector = &mut worker.policies.branch_selector;
    let sel_res = worker
        .runtime
        .clock
        .run_with_stop(sel_stop, clock::ZeroStop::FloorToOne, |active_clk| {
            selector.select_with_lp_with_learning(
                sel_input,
                sel_ctx,
                &mut select_rt,
                tables.cancel,
                active_clk,
            )
        })
        .value;
    let mut proof_bounds = select_rt.proof_bounds;
    if cert_pol.emit_vipr_certificate {
        proof_bounds = select::StrongBranchProofBounds::default();
    }
    let selected = match sel_res {
        Ok(outcome) => Some(outcome),
        Err(branch::BranchError::Stopped { .. }) => None,
        Err(err) => return Err(err),
    };
    worker.pending.metrics.record_phase_elapsed(
        metrics::Phase::StrongBranching,
        br_before,
        &worker.runtime.clock,
    );
    let Some(outcome) = selected else {
        let paused_lb = relax.node_lb.take().max(proof_bounds.lifted_node_lb);
        return Ok(ControlFlow::Break(Box::new(
            learning::build_paused_step_kind(node, worker, paused_lb.as_ref(), None),
        )));
    };

    Ok(ControlFlow::Continue((outcome, proof_bounds)))
}

/// Records the bound changes proved by probe arms on the node and in the inference tables.
fn apply_probe_fixings(
    node: &mut store::StoredNode,
    worker: &mut super::WorkerState,
    fixings: &[branch::DomainBoundChange],
) {
    for f in fixings {
        node.payload.deltas.push(
            trail::PendingBoundDelta::new(f.col, f.side, f.bound, trail::BoxOrigin::Exact)
                .with_depth(node.tree.depth),
        );
        learning::bump_dense_inference(
            &mut worker.policies.inference_scores,
            &mut worker.policies.inference_max,
            f.col,
        );
        worker.pending.pseudocosts.inference_bumps.push((f.col, 1));
        worker
            .policies
            .branch_selector
            .record_inference_bump(f.col, 1.0);
    }
    worker.pending.metrics.tightenings = worker
        .pending
        .metrics
        .tightenings
        .saturating_add(u64::try_from(fixings.len()).unwrap_or(0));
}

/// Spawns the two children of `step`, warm-started from the basis before node cuts when the cut
/// round captured one.
fn spawn_selected_children(
    spec: &super::NodeRunSpec<'_>,
    node: &store::StoredNode,
    worker: &mut super::WorkerState,
    relax: NodeRelaxation<'_>,
    (step, proof_bounds): (&branch::BranchStep, select::StrongBranchProofBounds),
    pre_cut_basis: Option<basis::BasisState>,
    cands: &[branch::BranchCandidate],
) -> super::NodeStepKind {
    let parent_basis = pre_cut_basis.unwrap_or_else(|| {
        worker
            .relaxation
            .lp
            .capture_basis(basis::CaptureWeights::Include)
    });
    let cand_ref = cands.iter().find(|c| c.col == step.selected_col);
    let branch_lp_value = cand_ref
        .map(|c| c.lp_value)
        .or_else(|| relax.primals.get(step.selected_col.slot()).copied())
        .filter(|v| v.is_finite());
    let plunge_dir = learning::plunge_direction(
        &worker.policies.branch_selector,
        cand_ref,
        step.selected_col,
        spec.incumbent_bound,
    );
    let lifted_parent_lb = relax.node_lb.max(proof_bounds.lifted_node_lb);
    let children = spawn::spawn_branch_children(
        node,
        step,
        spawn::SpawnContext {
            candidate: cand_ref,
            parent_lower: lifted_parent_lb.as_ref(),
            parent_lp_obj: Some(relax.objective_approx),
            pseudocosts: Some(worker.policies.branch_selector.table()),
            steering: Some(worker.policies.branch_selector.steering()),
            plunge_dir,
            down_proved_lower: proof_bounds.down_proved_lb.as_ref(),
            up_proved_lower: proof_bounds.up_proved_lb.as_ref(),
        },
        Some(&parent_basis),
        &mut worker.runtime.node_allocator,
        &mut worker.runtime.clock,
    )
    .map(|child| child.with_branch_lp_value(branch_lp_value));

    super::NodeStepKind::Branched {
        children: children.into(),
    }
}
