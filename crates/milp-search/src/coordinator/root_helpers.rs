//! Root restart orchestration, reduced-state carryover, and level-stop handoff helpers.

use std::sync::Arc;

use milp_core::space::validity;
use milp_core::{clock, domain, problem, space};
use milp_heur as heur;
use milp_model::kernel::{cert_policy, cut, cut_proof, metrics, trail};
use milp_model::lp_bridge::session;
use milp_model::policy;
use milp_presolve::postsolve;
use milp_simplex::bound;

use super::records;
use super::slice_policy;
use super::tree_loop;
use crate::branch::{close_reason, eval, pseudocost, reduced_costs, state};
#[cfg(feature = "vipr")]
use crate::vipr_bridge;
use crate::{self as search, clock_merge, commit, holds, restart, root};

/// Restarts the root on the committed global fixings, or resumes the restarted root stage a
/// previous slice suspended, and resets the tree's root-derived state to the result.
pub(super) fn run_root_restart(
    tree: &mut super::ResumableTreeState,
    resume: Option<restart::root_restart::SuspendedRestartRoot>,
    env: &tree_loop::TreeResumeEnv<'_>,
    accounting: super::SearchAccounting<'_>,
) -> Result<slice_policy::RestartStep, search::SearchError> {
    let cut_schedule = if env.mode == super::SolvePhaseMode::TreeQuantum {
        root::RootCutSchedule::RunInStage3Resumable
    } else {
        root::RootCutSchedule::RunInStage3
    };
    let fresh = resume.is_none();
    let formulation = slice_policy::Formulation::of(&tree.ctx_arc, &tree.root.initial_postsolve);
    let outcome = match resume {
        None => restart::root_restart::apply_root_restart(
            &mut tree.coord,
            &mut tree.ctx_arc,
            &mut tree.barrier_runner,
            env.mip_policy,
            env.cancel,
            super::SearchAccounting {
                global_clock: accounting.global_clock,
                global_metrics: accounting.global_metrics,
                heur_scheduler: accounting.heur_scheduler,
                heur_delta: accounting.heur_delta,
                observer: accounting.observer,
            },
            restart::root_restart::RestartLaunch {
                root_basis: tree.root.basis.as_ref(),
                cut_schedule,
            },
        )?,
        Some(pending) => restart::root_restart::run_restarted_root(
            &mut tree.coord,
            &mut tree.ctx_arc,
            &mut tree.barrier_runner,
            env.mip_policy,
            env.cancel,
            super::SearchAccounting {
                global_clock: accounting.global_clock,
                global_metrics: accounting.global_metrics,
                heur_scheduler: accounting.heur_scheduler,
                heur_delta: accounting.heur_delta,
                observer: accounting.observer,
            },
            restart::RestartRootResume::Suspended {
                pending,
                cut_schedule,
            },
        )?,
    };
    let global_clock = &mut *accounting.global_clock;
    let global_metrics = &mut *accounting.global_metrics;
    let observer = &mut *accounting.observer;
    let (restarted, sym_status, stopped_reason) = match outcome {
        restart::root_restart::RootRestartOutcome::Skipped
        | restart::root_restart::RootRestartOutcome::Closed => {
            if matches!(
                search::check_budget(env.mip_policy, global_clock, env.cancel),
                clock::CheckOutcome::Continue
            ) {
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
            if matches!(
                search::check_budget(env.mip_policy, global_clock, env.cancel),
                clock::CheckOutcome::Continue
            ) {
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
            ) && matches!(
                search::check_budget(env.mip_policy, global_clock, env.cancel),
                clock::CheckOutcome::Continue
            ) {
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
            tree.restart.pending_root = suspended;
            (None, symmetry_status, Some(reason))
        }
    };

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
    let sym_checked = matches!(sym_status, restart::SymmetryDetectionStatus::Checked);
    tree.symmetry.first_branch_done = sym_checked;
    if fresh {
        tree.restart.restarts_done = tree.restart.restarts_done.saturating_add(1);
        tree.symmetry.next_periodic_nodes = if sym_checked {
            nodes.saturating_add(u64::from(env.mip_policy.symmetry.detection_nodes.get()))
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
    tree.root.initial_root_dual = tree.coord.primal_dual.best_dual_bound.clone();
    tree.root.basis = None;
    tree.root.deferred_polish = None;
    tree.rc_handoff.entry = slice_policy::handoff_reduced_costs(
        formulation,
        tree.rc_handoff.root.take(),
        tree.rc_handoff.entry.take(),
    );
    let has_restarted = restarted.is_some();
    if let Some(r) = restarted {
        tree.root.basis = r.root_basis;
        tree.rc_handoff.root = r.root_reduced_costs;
    }
    tree.steering = pseudocost::SteeringTable::new();
    tree.steering
        .apply_pending(&tree.coord.tables.pending_pseudocosts);
    tree.barrier_runner.sync_steering(&mut tree.steering);
    tree.barrier_runner
        .sync_symmetry(tree.ctx_arc.symmetry.as_ref());
    if has_restarted {
        tree.symmetry.lex_cuts = super::StaticLexEmission::Pending;
        if sym_checked && tree.ctx_arc.symmetry.is_some() {
            let mut restart_sym_clk = clock::DetClock::new(
                clock::WorkerId::MAIN,
                env.mip_policy.execution.family_weights(),
            );
            emit_static_lex_cuts_into_coord(
                &mut tree.coord,
                &tree.ctx_arc,
                env.mip_policy,
                &mut restart_sym_clk,
            );
            let spent = clock_merge::merge_pending(&mut restart_sym_clk, global_clock);
            global_metrics.record_phase(metrics::Phase::PropagationConflict, spent);
            tree.symmetry.lex_cuts = super::StaticLexEmission::Emitted;
        }
    }

    Ok(stopped_reason.map_or(
        slice_policy::RestartStep::Continue,
        slice_policy::RestartStep::Stopped,
    ))
}

pub(super) fn maybe_polish_deferred_root_dual_bound(
    tree: &mut super::ResumableTreeState,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    global_clock: &mut clock::GlobalClock,
    global_metrics: &mut metrics::Metrics,
) -> Result<(), search::SearchError> {
    if cert_policy::CertificationPolicy::from_policy(mip_policy.cert).emit_vipr_certificate {
        return Ok(());
    }
    let Some(inc_obj) = tree
        .coord
        .primal_dual
        .incumbent
        .as_ref()
        .map(|inc| inc.point.objective.clone())
    else {
        return Ok(());
    };
    let should_run = tree
        .coord
        .primal_dual
        .best_dual_bound
        .as_ref()
        .is_some_and(|db| {
            tree.root.initial_root_dual.as_ref() == Some(db)
                && eval::polish::should_polish_dual_bound(
                    mip_policy.cert.mode,
                    Some(&inc_obj),
                    Some(db),
                )
        });
    if !should_run {
        return Ok(());
    }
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

    let mut lp = session::LpSession::from_lowered(rp.lowered, mip_policy.lp_bridge);
    let mut ready = search::SearchError::recoverable(
        lp.activate_objective(tree.ctx_arc.objective.active_slot),
    )?
    .is_some();
    for &(col, side, val) in &rp.deltas {
        ready = ready
            && matches!(
                search::SearchError::recoverable(lp.tighten_column(col, side, val))?,
                Some(bound::Tightened::Applied | bound::Tightened::Unchanged)
            );
    }
    if ready {
        if !rp.cuts.is_empty() {
            let batch_rows: Vec<(&[(problem::column::Id, i64)], domain::Range)> = rp
                .cuts
                .iter()
                .map(|(_, c)| (c.terms(), domain::Range::AtMost(c.upper())))
                .collect();
            if let Some(appended) =
                search::SearchError::recoverable(lp.append_global_integer_rows(&batch_rows))?
            {
                for (maybe_id, (sref, _)) in appended.into_iter().zip(rp.cuts.iter()) {
                    if let Some(row_id) = maybe_id {
                        lp.set_dynamic_cut_ref(row_id, sref.row_ref);
                    }
                }
            }
        }
        let _ = search::load_basis_or_cold(&mut lp, &rp.basis)?;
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
    mut payload: RootStopPayload<'_>,
    ctx_arc: Arc<state::LevelContext>,
    clone_state: holds::LexWorkingClone,
    fixings_table: &reduced_costs::GlobalFixingTable,
    #[cfg(feature = "vipr")] mut accounting: RootStopAccounting,
    #[cfg(not(feature = "vipr"))] accounting: RootStopAccounting,
) -> Result<super::ControlledSliceResult, search::SearchError> {
    let root_lazy_frac = ctx_arc
        .problems
        .original_problem
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);
    let gap_closed = !root_lazy_frac
        && match (&payload.outcome.best_dual_bound, &payload.outcome.final_inc) {
            (Some(lb), Some(inc)) => *lb >= inc.point.objective,
            _ => false,
        };
    let status = if gap_closed {
        search::SolveStatus::Optimal
    } else if payload.outcome.final_inc.is_none()
        && payload.outcome.infeasible_or_unbounded_ray.is_some()
    {
        search::SolveStatus::InfeasibleOrUnbounded
    } else {
        commit::strict_anytime_stop_status(
            payload.outcome.final_inc.as_ref(),
            payload.outcome.reason,
        )
    };
    let opt_w = if gap_closed && let Some(ref inc) = payload.outcome.final_inc {
        commit::verify::build_opt_witness(
            &ctx_arc.problems.original_problem,
            inc,
            payload.active_level,
        )
    } else {
        None
    };
    let inc_obj = payload
        .outcome
        .final_inc
        .as_ref()
        .map(|i| i.point.objective.clone());
    let final_dual = if gap_closed {
        inc_obj.clone().or(payload.outcome.best_dual_bound)
    } else {
        payload.outcome.best_dual_bound
    };
    #[cfg(feature = "vipr")]
    let (vipr_proof, vipr_status) = if gap_closed {
        vipr_bridge::emit_root_vipr_opt(
            payload.cert.vipr_recorder,
            payload.cert.prob,
            payload.active_level,
            payload.cert.mip_policy,
            payload.outcome.final_inc.as_ref(),
            &mut accounting.global_clock,
        )?
    } else {
        (
            None,
            if payload.cert.cert_pol.emit_vipr_certificate {
                crate::ViprStatus::NotProven
            } else {
                crate::ViprStatus::NotRequested
            },
        )
    };
    #[cfg(not(feature = "vipr"))]
    let vipr_status = if payload.cert.cert_pol.emit_vipr_certificate {
        crate::ViprStatus::NotProven
    } else {
        crate::ViprStatus::NotRequested
    };
    let keep_reduced = slice_policy::retain_tables(
        payload.carryover.table_retention,
        &ctx_arc,
        &payload.carryover.carried_orig_fixings,
    );
    let surviving = records::select_surviving_tables(
        keep_reduced,
        clone_state,
        fixings_table,
        payload.active_level,
    );
    let cached_reduced = Some(super::CachedReducedState {
        ctx: ctx_arc,
        pseudocost_table: keep_reduced
            .then_some(payload.carryover.carried_pseudocost_table)
            .flatten(),
        orig_fixings: if keep_reduced {
            payload.carryover.carried_orig_fixings
        } else {
            Vec::new()
        },
    });

    let resumable = payload.resumable.take();

    Ok(super::ControlledSliceResult {
        result: super::SingleLevelResult {
            outcome: search::LevelOutcome {
                level: payload.active_level,
                status,
                best_dual_bound: final_dual,
                best_incumbent: inc_obj,
                hold_state: search::HoldState::None,
                nodes_explored: accounting.global_metrics.nodes_processed().max(1),
                work_spent_sub_ticks: accounting.global_clock.level_sub_ticks(),
                incumbent_trail: search::IncumbentTrail::default(),
            },
            incumbent: payload.outcome.final_inc,
            ray: payload.outcome.infeasible_or_unbounded_ray,
            optimality: opt_w,
            carryover: records::LevelCarryover {
                final_basis: surviving.final_basis,
                surviving_cuts: surviving.surviving_cuts,
                carried_below: surviving.carried_below,
                surviving_clauses: surviving.surviving_clauses,
                surviving_fixings: surviving.surviving_fixings,
                surviving_pseudocosts: surviving.surviving_pseudocosts,
                root_postsolve: gap_closed.then_some(payload.carryover.initial_postsolve),
                root_reduced_costs: if gap_closed {
                    payload.outcome.root_reduced_costs
                } else {
                    None
                },
                cached_reduced,
            },
            heur_delta: accounting.heur_delta,
            telemetry: records::LevelTelemetry {
                metrics: accounting.global_metrics,
                closes: close_reason::CloseCounts::default(),
                cumulative_sub_ticks: accounting.global_clock.cumulative_sub_ticks(),
                cumulative_stats: accounting.global_clock.cumulative_stats(),
            },
            cert: records::LevelCertResult {
                vipr_status,
                #[cfg(feature = "vipr")]
                vipr_proof,
            },
        },
        resumable,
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

    let proof = cut_proof::CutProof::combined(
        validity::ValidityGuard::from_authorized(ctx.objective.base_validity, false),
        cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
    );
    let mut inserted_cuts = 0_u64;
    {
        let pool_mut = Arc::make_mut(&mut coord.tables.cuts.table);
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
    }
    if inserted_cuts > 0 {
        clk.record(clock::CounterFamily::Cut, inserted_cuts);
        coord.tables.cuts.rev = coord.tables.cuts.rev.saturating_add(1);
        coord.tables.cuts.last_writer = None;
    }

    if mip_policy.kernel.conflict_clauses.is_on() {
        let clauses_mut = Arc::make_mut(&mut coord.tables.clauses.table);
        let mut inserted_clauses = false;
        for pair in pairs {
            let lits = [
                trail::Literal::upper(pair.follower, 0),
                trail::Literal::lower(pair.leader, 1),
            ];
            if clauses_mut
                .insert_with_lbd(
                    &lits,
                    validity::ValidityGuard::from_authorized(ctx.objective.base_validity, false),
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
        if inserted_clauses {
            coord.tables.clauses.rev = coord.tables.clauses.rev.saturating_add(1);
            coord.tables.clauses.last_writer = None;
        }
    }
}

pub(super) fn map_pseudocosts_to_reduced(
    pending: pseudocost::PendingPseudocostUpdates,
    ps: &postsolve::Postsolve,
) -> Option<pseudocost::PendingPseudocostUpdates> {
    if ps.is_identity() {
        return Some(pending);
    }
    let fates = ps.column_fates()?;
    pending.remap_columns(|orig_col| {
        let &postsolve::Fate::Kept(red_col) = fates.get(orig_col.slot())? else {
            return None;
        };
        (ps.unmerged_original_column(red_col) == Some(orig_col)).then_some(red_col)
    })
}
