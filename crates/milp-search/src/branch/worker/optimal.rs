//! Fractional-candidate collection and node handling after an optimal LP solve.

use milp_core::clock;
use milp_core::problem::objective;
use milp_exact::number;
use milp_model::kernel::{cert_policy, metrics};
use milp_model::lp_bridge::{basis, session};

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
        worker.runtime.clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(num_rows.saturating_add(out.len())).unwrap_or(u64::MAX),
        );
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
        worker.runtime.clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(num_cols).unwrap_or(u64::MAX),
        );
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
    let mut cands = std::mem::take(&mut worker.scratch.candidates);
    let res = handle_optimal_node_with_cands(
        spec,
        node,
        worker,
        tables,
        view,
        (resolve_pass, step_start_sub),
        artifacts,
        &mut cands,
    );
    cands.clear();
    worker.scratch.candidates = cands;
    res
}

#[expect(
    clippy::too_many_arguments,
    reason = "borrowed scratch candidate buffer avoids per-node Vec allocation"
)]
fn handle_optimal_node_with_cands(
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
    cands: &mut Vec<branch::BranchCandidate>,
) -> Result<step::OptimalDisposition, branch::BranchError> {
    let (mut objective_approx, mut node_lb, own_lower_proven, orig_primals, lp_cutoff) = view;
    let strict_primal_storage: Option<Vec<f64>>;
    let mut active_primals: &[f64] = orig_primals;
    worker.sync_pending_conflicts_to_steering();
    fill_optimal_candidates(spec, worker, active_primals, cands);

    if cands.is_empty() {
        let lp_policy = worker.policies.mip.lp_bridge;
        let disp = {
            let int_req = eval::IntegralNodeRequest {
                ctx: spec.ctx,
                node,
                lp_policy,
                incumbent_bound: spec.incumbent_bound,
                incumbent_rank: spec.incumbent_rank,
                held_limits: spec.held_limits,
                node_lower: node_lb.as_ref(),
                own_lower_proven,
                objective_approx,
                cancel: tables.cancel,
            };
            eval::integral::evaluate_integral_node_with_scratch(
                int_req,
                active_primals,
                &worker.relaxation.trail,
                &mut worker.relaxation.lp,
                tables.cut_pool.as_deref_mut(),
                &mut worker.runtime.node_allocator,
                &mut worker.scratch.integral,
                &mut worker.runtime.clock,
            )?
        };
        match disp {
            eval::IntegralNodeDisposition::Accepted {
                incumbent,
                children,
                closure_proof,
            } => {
                return Ok(step::OptimalDisposition::Finished(Box::new(
                    super::NodeStepKind::IntegralAccepted {
                        incumbent: *incumbent,
                        children,
                        closure_proof,
                    },
                )));
            }
            eval::IntegralNodeDisposition::LazyReenqueue {
                child,
                applied_cut_refs,
                emitted_cuts,
            } => {
                artifacts.applied_cut_refs.extend(applied_cut_refs);
                artifacts.emitted_cuts.extend(emitted_cuts);
                return Ok(step::OptimalDisposition::Finished(Box::new(
                    super::NodeStepKind::LazyReenqueue { child: *child },
                )));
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
                    let fb_req = eval::IntegralNodeRequest {
                        ctx: spec.ctx,
                        node,
                        lp_policy,
                        incumbent_bound: spec.incumbent_bound,
                        incumbent_rank: spec.incumbent_rank,
                        held_limits: spec.held_limits,
                        node_lower: node_lb.as_ref(),
                        own_lower_proven,
                        objective_approx,
                        cancel: tables.cancel,
                    };
                    eval::fallback_branch_rejected_integral(
                        fb_req,
                        active_primals,
                        &worker.relaxation.trail,
                        &mut worker.relaxation.lp,
                        &mut worker.runtime.node_allocator,
                        &mut worker.runtime.clock,
                    )
                };
                let kind = match split {
                    Some((_, children)) => super::NodeStepKind::Branched { children },
                    None => learning::build_paused_step_kind(
                        node,
                        worker,
                        node_lb.as_ref(),
                        resume_basis,
                    ),
                };
                return Ok(step::OptimalDisposition::Finished(Box::new(kind)));
            }
            eval::IntegralNodeDisposition::Infeasible => {
                return Ok(step::OptimalDisposition::Finished(Box::new(
                    super::NodeStepKind::ClosedInfeasible,
                )));
            }
            eval::IntegralNodeDisposition::CutoffRejected { closure_proof } => {
                return Ok(step::OptimalDisposition::Finished(Box::new(
                    super::NodeStepKind::IntegralRejected { closure_proof },
                )));
            }
            eval::IntegralNodeDisposition::Rejected => {
                if resolve_pass == 0
                    && spec.ctx.problems.kernel_model.indicators().is_empty()
                    && !clock::CancelToken::any_cancelled(tables.cancel)
                    && !worker.runtime.clock.is_frame_expired()
                    && learning::node_stop_remaining(
                        step_start_sub,
                        spec.stop_sub_ticks,
                        &worker.runtime.clock,
                    ) != Some(0)
                {
                    let strict_t0 = worker.runtime.clock.spent_sub_ticks();
                    let strict_req =
                        session::LpRequest::from_policy(&worker.policies.mip.lp_bridge)
                            .with_cutoff(lp_cutoff);
                    let strict_out = worker.relaxation.lp.solve_warm_strict(
                        strict_req,
                        tables.cancel,
                        &mut worker.runtime.clock,
                    )?;
                    let strict_delta = worker
                        .runtime
                        .clock
                        .spent_sub_ticks()
                        .saturating_sub(strict_t0);
                    worker.pending.metrics.lp_solves =
                        worker.pending.metrics.lp_solves.saturating_add(1);
                    worker.pending.metrics.simplex_pivots = worker
                        .pending
                        .metrics
                        .simplex_pivots
                        .saturating_add(worker.relaxation.lp.last_solve_pivots());
                    worker
                        .pending
                        .metrics
                        .add_phase_sub_ticks(metrics::Phase::NodeLp, strict_delta);
                    worker.pending.metrics.node_lp_sub_ticks = worker
                        .pending
                        .metrics
                        .node_lp_sub_ticks
                        .saturating_add(strict_delta);
                    match strict_out {
                        session::LpOutcome::Infeasible { verified: true, .. } => {
                            return Ok(step::OptimalDisposition::Finished(Box::new(
                                super::NodeStepKind::ClosedInfeasible,
                            )));
                        }
                        session::LpOutcome::Cutoff { .. } => {
                            return Ok(step::OptimalDisposition::Finished(Box::new(
                                super::NodeStepKind::ClosedCutoff,
                            )));
                        }
                        session::LpOutcome::Optimal {
                            objective_approx: strict_obj,
                            safe_bound: strict_sb,
                            primal: strict_primal,
                            ..
                        } => {
                            let strict_own_lb =
                                strict_sb.map(|sb| spec.ctx.objective.bound_from_safe(sb.value()));
                            node_lb = node_lb.max(strict_own_lb);
                            if step::is_node_bound_dominated(spec, node_lb.as_ref()) {
                                return Ok(step::OptimalDisposition::Finished(Box::new(
                                    super::NodeStepKind::ClosedDominated,
                                )));
                            }
                            objective_approx = strict_obj;
                            strict_primal_storage = Some(strict_primal);
                            if let Some(sp) = strict_primal_storage.as_deref() {
                                active_primals = sp;
                            }
                            fill_optimal_candidates(spec, worker, active_primals, cands);
                        }
                        _ => {}
                    }
                }
                if cands.is_empty() {
                    let fb_req = eval::IntegralNodeRequest {
                        ctx: spec.ctx,
                        node,
                        lp_policy,
                        incumbent_bound: spec.incumbent_bound,
                        incumbent_rank: spec.incumbent_rank,
                        held_limits: spec.held_limits,
                        node_lower: node_lb.as_ref(),
                        own_lower_proven,
                        objective_approx,
                        cancel: tables.cancel,
                    };
                    let kind = if let Some((_, children)) = eval::fallback_branch_rejected_integral(
                        fb_req,
                        active_primals,
                        &worker.relaxation.trail,
                        &mut worker.relaxation.lp,
                        &mut worker.runtime.node_allocator,
                        &mut worker.runtime.clock,
                    ) {
                        super::NodeStepKind::Branched { children }
                    } else {
                        super::NodeStepKind::IntegralRejected {
                            closure_proof: eval::LeafClosureProof::Unproved,
                        }
                    };
                    return Ok(step::OptimalDisposition::Finished(Box::new(kind)));
                }
            }
        }
    }

    let br_before = worker.runtime.clock.spent_sub_ticks();
    let combined_metrics = learning::branch_metrics(spec.metrics, &worker.pending.metrics);
    let cert_pol = cert_policy::CertificationPolicy::from_policy(worker.policies.mip.cert);
    let dominance = match (cert_pol.emit_vipr_certificate, spec.incumbent_bound) {
        (true, _) | (_, None) => None,
        (false, Some(incumbent)) => {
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
    };
    let mut select_rt = select::LpSelectRuntime {
        lp: &mut worker.relaxation.lp,
        trail: &mut worker.relaxation.trail,
        learn_ctx: tables
            .clauses
            .as_deref_mut()
            .map(|clauses| probe::ProbeLearnContext {
                spec: (spec.ctx, &*node, worker.policies.mip),
                clauses,
                metrics: &mut worker.pending.metrics,
                pseudocosts: &mut worker.pending.pseudocosts,
                learned_clauses: &mut worker.pending.learned_clauses,
            }),
        dominance,
        proof_bounds: select::StrongBranchProofBounds::default(),
    };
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
    let sel_stop =
        learning::node_stop_remaining(step_start_sub, spec.stop_sub_ticks, &worker.runtime.clock);
    if sel_stop == Some(0) {
        return Ok(step::OptimalDisposition::Finished(Box::new(
            learning::build_paused_step_kind(node, worker, node_lb.as_ref(), None),
        )));
    }
    let sel_input = branch::BranchInput {
        node_id: node.id,
        depth: node.tree.depth,
        policy: &worker.policies.mip.branch,
        candidates: cands.as_slice(),
        metrics: &combined_metrics,
    };
    let sel_ctx =
        select::LpSelectContext::new(objective_approx, lp_cutoff, spec.ctx.objective.offset)
            .with_objective(spec.ctx.objective)
            .with_resolve_pass(resolve_pass);
    let sel_res = if let Some(rem) = sel_stop {
        let mut stop_guard = worker.runtime.clock.push_stop_frame_sub_ticks(rem);
        worker
            .policies
            .branch_selector
            .select_with_lp_with_learning(
                sel_input,
                sel_ctx,
                &mut select_rt,
                tables.cancel,
                stop_guard.clock_mut(),
            )
    } else {
        worker
            .policies
            .branch_selector
            .select_with_lp_with_learning(
                sel_input,
                sel_ctx,
                &mut select_rt,
                tables.cancel,
                &mut worker.runtime.clock,
            )
    };
    let mut proof_bounds = select_rt.proof_bounds;
    if cert_pol.emit_vipr_certificate {
        proof_bounds = select::StrongBranchProofBounds::default();
    }
    let sel_out = match sel_res {
        Ok(outcome) => outcome,
        Err(branch::BranchError::Stopped { .. }) => {
            worker.pending.metrics.record_phase_elapsed(
                metrics::Phase::StrongBranching,
                br_before,
                &worker.runtime.clock,
            );
            let paused_lb = node_lb.max(proof_bounds.lifted_node_lb);
            return Ok(step::OptimalDisposition::Finished(Box::new(
                learning::build_paused_step_kind(node, worker, paused_lb.as_ref(), None),
            )));
        }
        Err(err) => return Err(err),
    };
    worker.pending.metrics.record_phase_elapsed(
        metrics::Phase::StrongBranching,
        br_before,
        &worker.runtime.clock,
    );

    match sel_out {
        select::LpSelectOutcome::PruneNode { reason } => {
            Ok(step::OptimalDisposition::Finished(Box::new(match reason {
                branch::PruneReason::ObjectiveCutoff => super::NodeStepKind::ClosedCutoff,
                _ => super::NodeStepKind::ClosedInfeasible,
            })))
        }
        select::LpSelectOutcome::TightenedResolve(fixings) => {
            node.bound.lower = node
                .bound
                .lower
                .clone()
                .max(node_lb)
                .max(proof_bounds.lifted_node_lb);
            for f in &fixings {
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
            Ok(step::OptimalDisposition::ResolveAgain)
        }
        select::LpSelectOutcome::Branch(step) => {
            let parent_basis = match artifacts.pre_cut_basis.take() {
                Some(pre_cut) => pre_cut,
                None => worker
                    .relaxation
                    .lp
                    .capture_basis(basis::CaptureWeights::Include),
            };
            let cand_ref = cands.iter().find(|c| c.col == step.selected_col);
            let branch_lp_value = cand_ref
                .map(|c| c.lp_value)
                .or_else(|| active_primals.get(step.selected_col.slot()).copied())
                .filter(|v| v.is_finite());
            let plunge_dir = learning::plunge_direction(
                &worker.policies.branch_selector,
                cand_ref,
                step.selected_col,
                spec.incumbent_bound,
            );
            let lifted_parent_lb = node_lb.max(proof_bounds.lifted_node_lb);
            let [mut first, mut second] = spawn::spawn_branch_children(
                node,
                &step,
                spawn::SpawnContext {
                    candidate: cand_ref,
                    parent_lower: lifted_parent_lb.as_ref(),
                    parent_lp_obj: Some(objective_approx),
                    pseudocosts: Some(worker.policies.branch_selector.table()),
                    steering: Some(worker.policies.branch_selector.steering()),
                    plunge_dir,
                    down_proved_lower: proof_bounds.down_proved_lb.as_ref(),
                    up_proved_lower: proof_bounds.up_proved_lb.as_ref(),
                },
                Some(&parent_basis),
                &mut worker.runtime.node_allocator,
                &mut worker.runtime.clock,
            );
            first = first.with_branch_lp_value(branch_lp_value);
            second = second.with_branch_lp_value(branch_lp_value);
            Ok(step::OptimalDisposition::Finished(Box::new(
                super::NodeStepKind::Branched {
                    children: vec![first, second],
                },
            )))
        }
    }
}
