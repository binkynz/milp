//! Root restart orchestration, reduced-state carryover, and level-stop handoff helpers.

use std::sync::Arc;

use milp_core::space::validity;
use milp_core::{clock, domain, problem};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{cert_policy, cut, cut_proof, metrics, trail};
use milp_model::lp_bridge::session;
use milp_model::policy;
use milp_presolve::postsolve;
use milp_simplex::bound;

use super::records;
use super::slice_policy;
use super::tree_loop;
use crate::branch::{eval, pseudocost, reduced_costs, state};
use crate::{self as search, clock_merge, commit, holds, restart, root};

/// Restarts the root on the committed global fixings, or resumes the restarted root stage a
/// previous slice suspended, and resets the tree's root-derived state to the result.
pub(super) fn run_root_restart(
    tree: &mut super::ResumableTreeState,
    resume: Option<restart::root_restart::SuspendedRestartRoot>,
    env: &tree_loop::TreeResumeEnv<'_>,
    accounting: super::SearchAccounting<'_>,
) -> Result<slice_policy::RestartStep, search::SearchError> {
    let fresh = resume.is_none();
    let formulation = slice_policy::Formulation::of(&tree.ctx_arc, &tree.root.initial_postsolve);
    let super::SearchAccounting {
        global_clock,
        global_metrics,
        heur_scheduler,
        heur_delta,
        observer,
    } = accounting;
    let sub_mip_before = global_metrics.phase_sub_ticks(metrics::Phase::SubMip);
    let outcome = launch_root_restart(
        tree,
        resume,
        env,
        super::SearchAccounting {
            global_clock: &mut *global_clock,
            global_metrics: &mut *global_metrics,
            heur_scheduler,
            heur_delta,
            observer: &mut *observer,
        },
    );
    // Every restarted-root outcome (including Stopped, resumed restarts, and Skipped/Closed/
    // Infeasible/Unbounded/Err) may merge root-stage Phase::SubMip work into global_metrics;
    // record that delta on RootCarryover so it stays exempt from the tree global-cap numerator.
    let sub_mip_delta = global_metrics
        .phase_sub_ticks(metrics::Phase::SubMip)
        .saturating_sub(sub_mip_before);
    tree.root.sub_mip_sub_ticks = tree.root.sub_mip_sub_ticks.saturating_add(sub_mip_delta);
    let outcome = outcome?;
    let (restarted, sym_status, stopped_reason) = match outcome {
        restart::root_restart::RootRestartOutcome::Skipped
        | restart::root_restart::RootRestartOutcome::Closed => {
            report_tree_bound(tree, env, global_clock, observer);
            return Ok(slice_policy::RestartStep::Continue);
        }
        restart::root_restart::RootRestartOutcome::Infeasible => {
            return Ok(slice_policy::RestartStep::Infeasible);
        }
        restart::root_restart::RootRestartOutcome::Unbounded { ray } => {
            tree.coord.primal_dual.candidate_ray =
                ray.or_else(|| tree.coord.primal_dual.candidate_ray.take());
            return Ok(slice_policy::RestartStep::Unbounded);
        }
        restart::root_restart::RootRestartOutcome::Restarted(restarted) => {
            report_tree_bound(tree, env, global_clock, observer);
            let sym_status = restarted.symmetry_status;
            (Some(restarted), sym_status, None)
        }
        restart::root_restart::RootRestartOutcome::Stopped {
            reason,
            suspended,
            symmetry_status,
        } => {
            if !matches!(
                reason,
                clock::StopReason::WorkLimit | clock::StopReason::Cancelled
            ) {
                report_tree_bound(tree, env, global_clock, observer);
            }
            tree.restart.pending_root = suspended;
            (None, symmetry_status, Some(reason))
        }
    };

    let sym_checked = matches!(sym_status, restart::SymmetryDetectionStatus::Checked);
    note_root_restart(tree, env.mip_policy, global_metrics, fresh, sym_checked);
    let has_restarted = restarted.is_some();
    reset_root_state(tree, restarted, formulation);
    if has_restarted {
        tree.symmetry.lex_cuts = super::StaticLexEmission::Pending;
        if sym_checked && tree.ctx_arc.symmetry.is_some() {
            emit_restart_lex_cuts(tree, env.mip_policy, global_clock, global_metrics);
        }
    }

    Ok(stopped_reason.map_or(
        slice_policy::RestartStep::Continue,
        slice_policy::RestartStep::Stopped,
    ))
}

/// Runs a fresh root restart, or resumes `resume` where its slice budget stopped it.
fn launch_root_restart(
    tree: &mut super::ResumableTreeState,
    resume: Option<restart::root_restart::SuspendedRestartRoot>,
    env: &tree_loop::TreeResumeEnv<'_>,
    accounting: super::SearchAccounting<'_>,
) -> Result<restart::root_restart::RootRestartOutcome, search::SearchError> {
    let cut_schedule = if env.mode == super::SolvePhaseMode::TreeQuantum {
        root::RootCutSchedule::RunInStage3Resumable
    } else {
        root::RootCutSchedule::RunInStage3
    };
    match resume {
        None => restart::root_restart::apply_root_restart(
            &mut tree.coord,
            &mut tree.ctx_arc,
            &mut tree.barrier_runner,
            env.mip_policy,
            env.cancel,
            accounting,
            restart::root_restart::RestartLaunch {
                root_basis: tree.root.basis.as_ref(),
                steering: &mut tree.steering,
                cut_schedule,
            },
        ),
        Some(pending) => restart::root_restart::run_restarted_root(
            &mut tree.coord,
            &mut tree.ctx_arc,
            &mut tree.barrier_runner,
            env.mip_policy,
            env.cancel,
            accounting,
            restart::RestartRootResume::Suspended {
                pending,
                cut_schedule,
            },
        ),
    }
}

/// Reports the tree's dual bound unless the budget has already run out.
fn report_tree_bound(
    tree: &super::ResumableTreeState,
    env: &tree_loop::TreeResumeEnv<'_>,
    global_clock: &clock::GlobalClock,
    observer: &mut dyn search::SearchObserver,
) {
    if !matches!(
        search::check_budget(env.mip_policy, global_clock, env.cancel),
        clock::CheckOutcome::Continue
    ) {
        return;
    }
    search::report_dual_bound(
        observer,
        env.active_level,
        tree.coord.primal_dual.best_dual_bound.as_ref(),
        tree.coord
            .primal_dual
            .incumbent
            .as_ref()
            .map(|i| &i.point.objective),
        global_clock.cumulative_sub_ticks(),
    );
}

/// Rebases the restart triggers and the periodic symmetry schedule on the work done so far. Only
/// a fresh restart counts; a resumed one was counted when it launched.
fn note_root_restart(
    tree: &mut super::ResumableTreeState,
    mip_policy: &policy::MipPolicy,
    global_metrics: &metrics::Metrics,
    fresh: bool,
    sym_checked: bool,
) {
    let nodes = tree
        .prior
        .metrics
        .nodes_processed()
        .saturating_add(global_metrics.nodes_processed());
    let node_lp_now = tree
        .prior
        .metrics
        .phase_sub_ticks(metrics::Phase::NodeLp)
        .saturating_add(global_metrics.phase_sub_ticks(metrics::Phase::NodeLp));
    tree.symmetry.first_branch_done = sym_checked;
    if fresh {
        tree.restart.restarts_done = tree.restart.restarts_done.saturating_add(1);
        tree.symmetry.next_periodic_nodes = if sym_checked {
            nodes.saturating_add(u64::from(mip_policy.symmetry.detection_nodes.get()))
        } else {
            nodes
        };
        tree.restart.monitor.on_restart(
            node_lp_now,
            tree.coord.primal_dual.best_dual_bound.as_ref(),
            tree.coord.primal_dual.incumbent.as_ref(),
        );
    }
    tree.coord.restart.nodes_processed_at_restart = nodes;
    tree.coord.restart.node_lp_at_restart = node_lp_now;
}

/// Replaces the tree's root-derived state with that of `restarted`, dropping what the previous
/// formulation left when the restarted root stopped early, while keeping `tree.steering` (already
/// remapped on a fresh restart, untouched on resume) and rebroadcasting it to worker slots.
fn reset_root_state(
    tree: &mut super::ResumableTreeState,
    restarted: Option<Box<restart::root_restart::RestartedRoot>>,
    formulation: slice_policy::Formulation,
) {
    tree.root.initial_root_dual = tree.coord.primal_dual.best_dual_bound.clone();
    tree.root.basis = None;
    tree.root.deferred_polish = None;
    tree.rc_handoff.entry = slice_policy::handoff_reduced_costs(
        formulation,
        tree.rc_handoff.root.take(),
        tree.rc_handoff.entry.take(),
    );
    if let Some(r) = restarted {
        tree.root.basis = r.root_basis;
        tree.rc_handoff.root = r.root_reduced_costs;
    }
    tree.barrier_runner.sync_steering(&mut tree.steering);
    tree.barrier_runner
        .sync_symmetry(tree.ctx_arc.symmetry.as_ref());
}

/// Emits the static lex cuts of the restarted formulation, charged to conflict propagation.
fn emit_restart_lex_cuts(
    tree: &mut super::ResumableTreeState,
    mip_policy: &policy::MipPolicy,
    global_clock: &mut clock::GlobalClock,
    global_metrics: &mut metrics::Metrics,
) {
    let mut restart_sym_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    emit_static_lex_cuts_into_coord(
        &mut tree.coord,
        &tree.ctx_arc,
        mip_policy,
        &mut restart_sym_clk,
    );
    let spent = clock_merge::merge_pending(&mut restart_sym_clk, global_clock);
    global_metrics.record_phase(metrics::Phase::PropagationConflict, spent);
    tree.symmetry.lex_cuts = super::StaticLexEmission::Emitted;
}

pub(super) fn maybe_polish_deferred_root_dual_bound(
    tree: &mut super::ResumableTreeState,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    global_clock: &mut clock::GlobalClock,
    global_metrics: &mut metrics::Metrics,
) -> Result<(), search::SearchError> {
    let Some(inc_obj) = polishable_incumbent(tree, mip_policy) else {
        return Ok(());
    };
    let Some(rem) = search::remaining_work_sub_ticks(mip_policy, global_clock)
        .map_or(Some(u64::MAX / 2), |r| (r > 0).then_some(r))
    else {
        return Ok(());
    };
    let Some(rp) = tree.root.deferred_polish.take() else {
        return Ok(());
    };

    let mut main_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let mut frame = main_clk.push_stop_frame_sub_ticks(rem);

    if let Some(mut lp) = rebuild_root_lp(rp, tree.ctx_arc.objective.active_slot, mip_policy)? {
        let req = session::LpRequest::from_policy(&mip_policy.lp_bridge)
            .with_capture_primal(policy::Switch::Off);
        let polished = lp.solve(req, cancel, frame.clock_mut());
        if let Some(session::LpOutcome::Optimal { safe_bound, .. }) =
            search::SearchError::recoverable(polished)?
        {
            let mut root_lb = safe_bound
                .map(|sb| tree.ctx_arc.objective.bound_from_safe(sb.value()))
                .max(tree.coord.primal_dual.best_dual_bound.clone());
            let pol = eval::polish::polish_optimal_dual_bound(
                &mut lp,
                eval::polish::DualPolishRequest {
                    ctx: &tree.ctx_arc,
                    certified: mip_policy.cert.mode,
                    incumbent: Some(&inc_obj),
                    current_lb: root_lb.as_ref(),
                    cancel,
                },
                frame.clock_mut(),
            );
            pol.apply_monotone(&mut root_lb);
            if let Some(next_lb) = root_lb
                && tree
                    .coord
                    .primal_dual
                    .best_dual_bound
                    .as_ref()
                    .is_none_or(|old| next_lb > *old)
            {
                tree.coord.primal_dual.best_dual_bound = Some(next_lb);
            }
        }
    }
    let _ = frame.finish();
    let mut metrics_delta = metrics::MetricsDelta::new();
    clock_merge::charge_root_node_lp(&mut main_clk, global_clock, &mut metrics_delta);
    global_metrics.merge_delta(&metrics_delta);

    Ok(())
}

/// Incumbent objective worth polishing the root bound against: the tree still rests on the root's
/// own bound, and exact polishing could close the gap to the incumbent.
fn polishable_incumbent(
    tree: &super::ResumableTreeState,
    mip_policy: &policy::MipPolicy,
) -> Option<number::Rational> {
    if cert_policy::CertificationPolicy::from_policy(mip_policy.cert).emit_vipr_certificate {
        return None;
    }
    let inc_obj = &tree.coord.primal_dual.incumbent.as_ref()?.point.objective;
    let bound = tree.coord.primal_dual.best_dual_bound.as_ref()?;
    let should_run = tree.root.initial_root_dual.as_ref() == Some(bound)
        && eval::polish::should_polish_dual_bound(mip_policy.cert.mode, Some(inc_obj), Some(bound));
    should_run.then(|| inc_obj.clone())
}

/// Rebuilds the final root LP with its deltas, cuts, and basis, or `None` when a recoverable
/// numerical failure leaves a delta unapplied.
fn rebuild_root_lp(
    polish: super::DeferredRootPolish,
    active_slot: usize,
    mip_policy: &policy::MipPolicy,
) -> Result<Option<session::LpSession>, search::SearchError> {
    let mut lp = session::LpSession::from_lowered(polish.lowered, mip_policy.lp_bridge);
    let mut ready = search::SearchError::recoverable(lp.activate_objective(active_slot))?.is_some();
    for &(col, side, val) in &polish.deltas {
        ready = ready
            && matches!(
                search::SearchError::recoverable(lp.tighten_column(col, side, val))?,
                Some(bound::Tightened::Applied | bound::Tightened::Unchanged)
            );
    }
    if !ready {
        return Ok(None);
    }
    if !polish.cuts.is_empty() {
        let batch_rows: Vec<(&[(problem::column::Id, i64)], domain::Range)> = polish
            .cuts
            .iter()
            .map(|(_, c)| (c.terms(), domain::Range::AtMost(c.upper())))
            .collect();
        if let Some(appended) =
            search::SearchError::recoverable(lp.append_global_integer_rows(&batch_rows))?
        {
            for (maybe_id, (sref, _)) in appended.into_iter().zip(polish.cuts.iter()) {
                if let Some(row_id) = maybe_id {
                    lp.set_dynamic_cut_ref(row_id, *sref);
                }
            }
        }
    }
    let _ = search::load_basis_or_cold(&mut lp, &polish.basis)?;

    Ok(Some(lp))
}

pub(super) struct RootStopPayload<'a> {
    pub(super) active_level: problem::objective::LevelId,
    pub(super) outcome: records::RootStopOutcomeState,
    pub(super) carryover: records::RootStopCarryover,
    pub(super) resumable: Option<super::ResumableBlockState>,
    pub(super) cert: records::RootStopCert<'a>,
}

pub(super) struct RootStopAccounting {
    pub(super) global_metrics: metrics::Metrics,
    pub(super) heur_delta: heur::scheduler::SchedulerDelta,
    pub(super) global_clock: clock::GlobalClock,
}

pub(super) fn finalize_root_stop_result(
    payload: RootStopPayload<'_>,
    ctx_arc: Arc<state::LevelContext>,
    clone_state: holds::LexWorkingClone,
    fixings_table: &reduced_costs::GlobalFixingTable,
    mut accounting: RootStopAccounting,
) -> Result<super::ControlledSliceResult, search::SearchError> {
    let active_level = payload.active_level;
    let outcome = payload.outcome;
    let gap_closed = records::gap_closed(
        &ctx_arc.problems.original_problem,
        outcome.best_dual_bound.as_ref(),
        outcome.final_inc.as_ref(),
    );
    let status = if gap_closed {
        search::SolveStatus::Optimal
    } else if outcome.final_inc.is_none() && outcome.infeasible_or_unbounded_ray.is_some() {
        search::SolveStatus::InfeasibleOrUnbounded
    } else {
        commit::strict_anytime_stop_status(outcome.final_inc.as_ref(), outcome.reason)
    };
    let optimality = if gap_closed && let Some(ref inc) = outcome.final_inc {
        commit::verify::build_opt_witness(&ctx_arc.problems.original_problem, inc, active_level)
    } else {
        None
    };
    let inc_obj = outcome
        .final_inc
        .as_ref()
        .map(|i| i.point.objective.clone());
    let final_dual = if gap_closed {
        inc_obj.clone().or(outcome.best_dual_bound)
    } else {
        outcome.best_dual_bound
    };
    let cert = if gap_closed {
        payload.cert.emit(
            active_level,
            outcome.final_inc.as_ref(),
            &mut accounting.global_clock,
        )?
    } else {
        records::LevelCertResult::unproven(payload.cert.cert_pol)
    };
    let mut carryover =
        payload
            .carryover
            .into_level_carryover(ctx_arc, clone_state, fixings_table, active_level);
    if gap_closed {
        carryover.root_reduced_costs = outcome.root_reduced_costs;
    } else {
        carryover.root_postsolve = None;
    }

    Ok(super::ControlledSliceResult {
        result: super::SingleLevelResult {
            outcome: records::unheld_outcome(
                active_level,
                status,
                final_dual,
                inc_obj,
                accounting.global_metrics.nodes_processed().max(1),
                &accounting.global_clock,
            ),
            incumbent: outcome.final_inc,
            ray: outcome.infeasible_or_unbounded_ray,
            optimality,
            carryover,
            heur_delta: accounting.heur_delta,
            telemetry: records::LevelTelemetry::without_closes(
                accounting.global_metrics,
                &accounting.global_clock,
            ),
            cert,
        },
        resumable: payload.resumable,
    })
}

pub(super) fn emit_static_lex_cuts_into_coord(
    coord: &mut commit::CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    clk: &mut clock::DetClock,
) {
    if !cert_policy::CertificationPolicy::from_policy(mip_policy.cert)
        .permits_symmetry(mip_policy.symmetry.enabled)
    {
        return;
    }
    let Some(sym) = ctx.symmetry.as_deref() else {
        return;
    };
    let pairs = sym.enforced_lex_pairs(&mip_policy.symmetry);
    if pairs.is_empty() {
        return;
    }

    let proof = cut_proof::CutProof::uncertified(validity::ValidityGuard::from_authorized(
        ctx.objective.base_validity,
        false,
    ));
    let mut inserted_cuts = 0_u64;
    let _moved = coord.tables.cuts.mutate_if(None, |pool_mut| {
        for pair in pairs {
            if let Some(c) = cut::Cut::new(
                cut::SeparatorSlot::Implied,
                vec![(pair.follower, 1), (pair.leader, -1)],
                0,
                proof.clone(),
            ) && let Some(stamped) = pool_mut.insert(c)
            {
                let already_sticky = pool_mut
                    .entry(stamped.row_ref)
                    .is_some_and(|entry| entry.is_sticky());
                pool_mut.mark_active(stamped.row_ref);
                pool_mut.mark_sticky(stamped.row_ref);
                if !already_sticky {
                    inserted_cuts = inserted_cuts.saturating_add(1);
                }
            }
        }

        inserted_cuts > 0
    });
    if inserted_cuts > 0 {
        clk.record(clock::CounterFamily::Cut, inserted_cuts);
    }

    if mip_policy.kernel.conflict_clauses.is_on() {
        let _moved = coord.tables.clauses.mutate_if(None, |clauses_mut| {
            let mut inserted_clauses = false;
            for pair in pairs {
                let lits = [
                    trail::Literal::upper(pair.follower, 0),
                    trail::Literal::lower(pair.leader, 1),
                ];
                if clauses_mut
                    .insert_with_lbd(
                        &lits,
                        validity::ValidityGuard::from_authorized(
                            ctx.objective.base_validity,
                            false,
                        ),
                        1,
                        ctx.objective.active_level,
                        None,
                        clk,
                    )
                    .is_some()
                {
                    inserted_clauses = true;
                }
            }

            inserted_clauses
        });
    }
}

pub(super) fn map_pseudocosts_to_reduced(
    pending: pseudocost::PendingPseudocostUpdates,
    ps: &postsolve::Postsolve,
) -> Option<pseudocost::PendingPseudocostUpdates> {
    if ps.is_identity() {
        return Some(pending);
    }
    pending.remap_columns(|orig| ps.unmerged_reduced_column(orig.into()).map(Into::into))
}
