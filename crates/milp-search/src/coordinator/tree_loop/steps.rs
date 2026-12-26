//! Tree search loop helpers: symmetry trigger, restart handling, paused progress checks,
//! and quantum-stop result construction.

use std::sync::Arc;

use milp_core::{clock, invariant, util};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{cert_policy, conflict, metrics, regime};
use milp_model::policy;
use milp_simplex::session::snapshot;

use super::super::{merge_into_metrics, records, root_helpers};
use crate::branch::store;
#[cfg(feature = "vipr")]
use crate::vipr_bridge;
use crate::{self as search, epoch, restart};

type PausedProgressSnapshot = Vec<(
    milp_core::space::node::NodeId,
    usize,
    Option<number::Rational>,
    Option<Arc<snapshot::Snapshot>>,
    Option<Arc<snapshot::Snapshot>>,
)>;

/// Tree progress at the start of an epoch, compared afterwards to detect one that did nothing.
pub(super) struct EpochMark {
    paused: Option<PausedProgressSnapshot>,
    frontier_len: usize,
    nodes: u64,
    pivots: u64,
    incumbent_rev: u64,
    fixings_rev: u64,
    pool_rev: u64,
}

impl EpochMark {
    pub(super) fn of(
        tree: &super::super::ResumableTreeState,
        global_metrics: &metrics::Metrics,
    ) -> Self {
        Self {
            paused: snapshot_paused_progress(tree.coord.tree.open.paused()),
            frontier_len: tree.coord.tree.open.queued_len(),
            nodes: global_metrics.nodes_processed(),
            pivots: global_metrics.simplex_pivots(),
            incumbent_rev: tree.coord.primal_dual.incumbent_rev,
            fixings_rev: tree.coord.fixings.table.rev(),
            pool_rev: tree.coord.tables.cuts.rev(),
        }
    }

    /// Whether the epoch only retried paused tasks and moved none of them, so that the next one
    /// would repeat it.
    pub(super) fn is_unchanged(
        &self,
        tree: &super::super::ResumableTreeState,
        global_metrics: &metrics::Metrics,
    ) -> bool {
        let Some(prev_paused) = &self.paused else {
            return false;
        };
        tree.coord.tree.open.queued_len() == self.frontier_len
            && global_metrics.simplex_pivots() == self.pivots
            && global_metrics.nodes_processed()
                <= self.nodes.saturating_add(util::sat_u64(prev_paused.len()))
            && tree.coord.primal_dual.incumbent_rev == self.incumbent_rev
            && tree.coord.fixings.table.rev() == self.fixings_rev
            && tree.coord.tables.cuts.rev() == self.pool_rev
            && paused_progress_unchanged(tree.coord.tree.open.paused(), prev_paused)
    }
}

/// Points the frontier, the workers, and node selection at `search_regime`.
pub(super) fn sync_regime(
    tree: &mut super::super::ResumableTreeState,
    search_regime: regime::SearchRegime,
    nodes_processed: u64,
) {
    tree.coord.tree.open.sync_regime(search_regime);
    tree.barrier_runner.sync_regime(search_regime);
    tree.coord
        .tree
        .open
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
            nodes_processed,
            dual_stall_epochs: tree.restart.monitor.dual_stall_epochs(),
        });
}

fn snapshot_paused_progress(
    paused_tasks: &[epoch::PausedNodeRecord],
) -> Option<PausedProgressSnapshot> {
    (!paused_tasks.is_empty()).then(|| {
        paused_tasks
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
            .collect()
    })
}

/// Compares live `paused_tasks` against `prev` element-by-element without allocating a snapshot.
fn paused_progress_unchanged(
    paused_tasks: &[epoch::PausedNodeRecord],
    prev: &PausedProgressSnapshot,
) -> bool {
    if paused_tasks.len() != prev.len() {
        return false;
    }
    paused_tasks.iter().zip(prev.iter()).all(
        |(p, (prev_id, prev_deltas, prev_lb, prev_basis, prev_comp))| {
            p.node.id == *prev_id
                && p.node.payload.deltas.len() == *prev_deltas
                && p.node.bound.lower == *prev_lb
                && opt_snapshot_eq(p.node.payload.basis.as_ref(), prev_basis.as_ref())
                && opt_snapshot_eq(p.node.payload.completion_basis.as_ref(), prev_comp.as_ref())
        },
    )
}

fn opt_snapshot_eq(
    live: Option<&milp_model::lp_bridge::basis::BasisState>,
    prev: Option<&Arc<snapshot::Snapshot>>,
) -> bool {
    match (live, prev) {
        (None, None) => true,
        (Some(a), Some(b)) => a.snapshot == *b,
        _ => false,
    }
}

pub(super) fn maybe_run_tree_symmetry(
    tree: &mut super::super::ResumableTreeState,
    cert_pol: cert_policy::CertificationPolicy,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    global_clock: &mut clock::GlobalClock,
    global_metrics: &mut metrics::Metrics,
    combined_metrics: &mut metrics::Metrics,
) -> Result<Option<clock::StopReason>, search::SearchError> {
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
    if !should_run_sym {
        return Ok(None);
    }
    tree.symmetry.first_branch_done = true;
    if mip_policy.symmetry.trigger == policy::SymmetryTrigger::Periodic {
        tree.symmetry.next_periodic_nodes = combined_metrics
            .nodes_processed()
            .saturating_add(u64::from(mip_policy.symmetry.detection_nodes.get()));
    }
    let mut sym_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let rem_sym = search::remaining_work_sub_ticks(mip_policy, global_clock);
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
        if tree.symmetry.lex_cuts == super::super::StaticLexEmission::Pending {
            root_helpers::emit_static_lex_cuts_into_coord(
                &mut tree.coord,
                &tree.ctx_arc,
                mip_policy,
                &mut sym_clk,
            );
            tree.symmetry.lex_cuts = super::super::StaticLexEmission::Emitted;
        }
    }
    let sd = sym_clk.take_delta();
    global_metrics.record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
    combined_metrics.record_phase(metrics::Phase::PropagationConflict, sd.sub_ticks());
    global_clock.merge_deltas([sd]);
    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, global_clock, cancel)
    {
        return Ok(Some(reason));
    }
    Ok(None)
}

pub(super) enum RestartLoopAction {
    Continue,
    Break,
    Exit(restart::finalize::TreeExit),
}

pub(super) fn handle_restart_decision(
    restart_decision: restart::RestartDecision,
    tree: &mut super::super::ResumableTreeState,
    env: &super::TreeResumeEnv<'_>,
    acct: super::super::SearchAccounting<'_>,
) -> Result<RestartLoopAction, search::SearchError> {
    let mip_policy = env.mip_policy;
    match restart_decision {
        restart::RestartDecision::None => Ok(RestartLoopAction::Continue),
        restart::RestartDecision::CleanFrontier => {
            match restart::root_restart::apply_clean_frontier_restart(
                &mut tree.coord,
                &tree.ctx_arc,
                tree.root.basis.as_ref(),
                mip_policy,
                acct.global_metrics,
            )? {
                restart::root_restart::CleanFrontierOutcome::Skipped => {
                    Ok(RestartLoopAction::Continue)
                }
                restart::root_restart::CleanFrontierOutcome::Applied => {
                    tree.restart.restarts_done = tree.restart.restarts_done.saturating_add(1);
                    tree.coord.restart.nodes_processed_at_restart = tree
                        .prior
                        .metrics
                        .nodes_processed()
                        .saturating_add(acct.global_metrics.nodes_processed());
                    tree.coord.restart.node_lp_at_restart = tree
                        .prior
                        .metrics
                        .phase_sub_ticks(metrics::Phase::NodeLp)
                        .saturating_add(
                            acct.global_metrics.phase_sub_ticks(metrics::Phase::NodeLp),
                        );
                    tree.restart.monitor.on_restart(
                        tree.coord.restart.node_lp_at_restart,
                        tree.coord.primal_dual.best_dual_bound.as_ref(),
                        tree.coord.primal_dual.incumbent.as_ref(),
                    );
                    let epoch_gen = u32::try_from(tree.coord.restart.generation).map_err(|_| {
                        search::SearchError::Invariant {
                            detail: invariant::Error::new(
                                &"coordinator::tree_loop::steps::epoch_gen_overflow",
                            ),
                        }
                    })?;
                    tree.barrier_runner.clean_frontier_epoch_sync(epoch_gen);
                    Ok(RestartLoopAction::Continue)
                }
                restart::root_restart::CleanFrontierOutcome::Closed => Ok(RestartLoopAction::Break),
                restart::root_restart::CleanFrontierOutcome::Infeasible => Ok(
                    RestartLoopAction::Exit(restart::finalize::TreeExit::Infeasible),
                ),
            }
        }
        restart::RestartDecision::RestartRoot => {
            let step_exit = root_helpers::run_root_restart(tree, None, env, acct)?.into_exit();
            Ok(match step_exit {
                Some(e) => RestartLoopAction::Exit(e),
                None => RestartLoopAction::Continue,
            })
        }
    }
}

pub(super) fn build_quantum_stop_result(
    mut tree: super::super::ResumableTreeState,
    active_level: milp_core::problem::objective::LevelId,
    reason: clock::StopReason,
    cert_pol: cert_policy::CertificationPolicy,
    global_clock: clock::GlobalClock,
    global_metrics: metrics::Metrics,
    (heur_scheduler, heur_delta): (
        heur::scheduler::HeurScheduler,
        heur::scheduler::SchedulerDelta,
    ),
) -> super::super::ControlledSliceResult {
    let status = crate::commit::strict_anytime_stop_status(
        tree.coord.primal_dual.incumbent.as_ref(),
        reason,
    );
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
    merge_into_metrics(&mut tree.prior.metrics, &global_metrics);
    tree.prior.heur = heur_scheduler;

    super::super::ControlledSliceResult {
        result: super::super::SingleLevelResult {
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
                carried_below: 0,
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
                closes: std::mem::take(&mut tree.coord.tree.closes),
                cumulative_sub_ticks: global_clock.cumulative_sub_ticks(),
                cumulative_stats: global_clock.cumulative_stats(),
            },
            cert: records::LevelCertResult {
                #[cfg(feature = "vipr")]
                vipr_status: {
                    let _ = cert_pol;
                    vipr_bridge::stopped_vipr_status(tree.prior.vipr_recorder.as_ref())
                },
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
        resumable: Some(super::super::ResumableBlockState::TreeSearch(Box::new(
            tree,
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::space::node as space_node;
    use milp_exact::number;
    use milp_model::lp_bridge::{basis, direct, session};
    use milp_model::policy;

    use crate::branch::{state, store, trail};
    use crate::epoch;

    fn capture_two_distinct_bases() -> (basis::BasisState, basis::BasisState) {
        let mut mb = builder::Builder::new();
        let x = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let y = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1), (y, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let lowered = Arc::new(direct::lower_kernel_model(&bundle.kernel_model).unwrap());
        let pol = policy::MipPolicy::default();
        let mut lp = session::LpSession::from_lowered(lowered, pol.lp_bridge);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
        let b1 = lp.capture_basis(basis::CaptureWeights::Include);
        let req = session::LpRequest::from_policy(&pol.lp_bridge);
        let _ = lp.solve(req, None, &mut clk).unwrap();
        let b2 = lp.capture_basis(basis::CaptureWeights::Include);
        assert_ne!(b1.snapshot, b2.snapshot);
        (b1, b2)
    }

    fn make_paused_record(
        id: space_node::NodeId,
        lb: Option<i64>,
        b: Option<basis::BasisState>,
        cb: Option<basis::BasisState>,
        extra_delta: bool,
    ) -> epoch::PausedNodeRecord {
        let mut node = store::StoredNode::root(id, 0);
        node.bound.lower = lb.map(number::Rational::from);
        node.payload.basis = b;
        node.payload.completion_basis = cb;
        if extra_delta {
            node.payload.deltas.push(trail::PendingBoundDelta::new(
                column::Id::new(0),
                domain::Side::Lower,
                1,
                trail::BoxOrigin::Exact,
            ));
        }
        epoch::PausedNodeRecord::from_node(
            clock::WorkerId::MAIN,
            node,
            store::PausedTaskKind::NodeLp,
        )
    }

    #[test]
    fn paused_progress_unchanged_detects_all_progress_mutations() {
        let (b1, b2) = capture_two_distinct_bases();
        let id1 = space_node::NodeId::new(0, 1);
        let id2 = space_node::NodeId::new(0, 2);
        let base = vec![make_paused_record(
            id1,
            Some(5),
            Some(b1.clone()),
            Some(b2.clone()),
            false,
        )];
        let snap = super::snapshot_paused_progress(&base).unwrap();

        // Identical live state matches (structural snapshot equality).
        let same = vec![make_paused_record(
            id1,
            Some(5),
            Some(b1.clone()),
            Some(b2.clone()),
            false,
        )];
        assert!(super::paused_progress_unchanged(&same, &snap));

        // Length mismatch.
        assert!(!super::paused_progress_unchanged(&[], &snap));
        let longer = vec![
            make_paused_record(id1, Some(5), Some(b1.clone()), Some(b2.clone()), false),
            make_paused_record(id2, None, None, None, false),
        ];
        assert!(!super::paused_progress_unchanged(&longer, &snap));

        // Node id mismatch.
        let diff_id = vec![make_paused_record(
            id2,
            Some(5),
            Some(b1.clone()),
            Some(b2.clone()),
            false,
        )];
        assert!(!super::paused_progress_unchanged(&diff_id, &snap));

        // Deltas length mismatch.
        let diff_deltas = vec![make_paused_record(
            id1,
            Some(5),
            Some(b1.clone()),
            Some(b2.clone()),
            true,
        )];
        assert!(!super::paused_progress_unchanged(&diff_deltas, &snap));

        // Lower bound mismatch.
        let diff_lb = vec![make_paused_record(
            id1,
            Some(6),
            Some(b1.clone()),
            Some(b2.clone()),
            false,
        )];
        assert!(!super::paused_progress_unchanged(&diff_lb, &snap));

        // Basis mismatch (None vs Some, and differing snapshot).
        let no_basis = vec![make_paused_record(
            id1,
            Some(5),
            None,
            Some(b2.clone()),
            false,
        )];
        assert!(!super::paused_progress_unchanged(&no_basis, &snap));
        let diff_basis = vec![make_paused_record(
            id1,
            Some(5),
            Some(b2.clone()),
            Some(b2.clone()),
            false,
        )];
        assert!(!super::paused_progress_unchanged(&diff_basis, &snap));

        // Completion basis mismatch (None vs Some, and differing snapshot).
        let no_comp = vec![make_paused_record(
            id1,
            Some(5),
            Some(b1.clone()),
            None,
            false,
        )];
        assert!(!super::paused_progress_unchanged(&no_comp, &snap));
        let diff_comp = vec![make_paused_record(
            id1,
            Some(5),
            Some(b1.clone()),
            Some(b1),
            false,
        )];
        assert!(!super::paused_progress_unchanged(&diff_comp, &snap));
    }
}
