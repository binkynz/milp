//! Parallel root portfolio rounds (`CutLoop` + `AuxLp` + `DiveWorker`) and settled
//! `AuxSettlement` adoption.

use std::sync::Arc;

use milp_core::{clock, exec};
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, completion_working, session, verify};
use milp_model::policy;

use super::steering;
use crate::{self as search, commit, node_tasks, root_tasks, worker_budget};

pub(super) fn run_parallel_rounds(
    req_in: &super::ParRootRequest<'_>,
    targets: &mut super::ParRootTargets<'_>,
    acc: super::ParRootState,
    effective_workers: usize,
) -> Result<super::ParRootOutcome, search::SearchError> {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    let execution = req_in.execution;
    let exact_held = req_in.exact_held;
    let held_levels = req_in.held_levels;
    let cancel = req_in.cancel;
    let primary_lp = &mut *targets.primary_lp;
    let cut_pool = &mut *targets.cut_pool;
    let fixings = &mut *targets.fixings;
    let global_clock = &mut *targets.global_clock;
    let det_clock = &mut *targets.det_clock;
    let delta = &mut *targets.delta;
    let heur_scheduler = &mut *targets.heur_scheduler;
    let heur_delta = &mut *targets.heur_delta;
    let observer = &mut *targets.observer;

    let par_pol = &mip_policy.search.par_root;
    let prob = &ctx.problems.problem;
    let mut cut_loop_advanced = false;
    let mut cut_loop_lp: Option<Box<session::LpSession>> = None;
    let super::ParRootState {
        mut best_incumbent,
        mut best_safe_bound,
        mut best_basis,
        mut settled_primals,
        mut steering_primals,
        mut last_lp_outcome,
        mut best_reduced_costs,
        mut candidate_ray,
    } = acc;

    // Parallel root rounds (CutLoop + AuxLp + DiveWorker) metered strictly via DetClock.
    let lowered_arc = Arc::clone(primary_lp.lowered());
    let num_rounds = par_pol.max_rounds.get().clamp(1, 4);

    for round_idx in 0..num_rounds {
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, global_clock, cancel)
        {
            return Ok(super::ParRootOutcome::Stopped {
                reason,
                best_dual_bound: best_safe_bound,
                incumbent: best_incumbent,
                candidate_ray,
            });
        }

        let primary_already_settled = last_lp_outcome
            .as_ref()
            .is_some_and(steering::is_outcome_settled);
        if primary_already_settled {
            break;
        }

        let global_rem_sub_ticks = search::remaining_work_sub_ticks(mip_policy, global_clock);
        let root_lp_spent = delta
            .phase_sub_ticks
            .get(metrics::Phase::RootLp.index())
            .copied()
            .unwrap_or(0);
        let allow_aux = round_idx == 0
            && par_pol.aux_lp_enabled.is_on()
            && !primary_already_settled
            && (root_lp_spent >= policy::DetBudget::from_ticks(16).sub_ticks()
                || par_pol.initial_lp_before_spawn.is_off());

        let base_worker_budget = steering::par_root_round_lp_cap_sub_ticks(
            round_idx,
            mip_policy.search.budgets.root_stage_cap,
        );
        let role_plan = steering::build_role_plan(effective_workers, par_pol, allow_aux);
        let dive_setup_sub_ticks = search::root::schedule::lp_role_setup_sub_ticks(
            &mip_policy.execution.family_weights(),
            &ctx.problems.kernel_model,
        );
        let cap_spec = worker_budget::ParRootCapSpec {
            worker_stage_budget_sub_ticks: base_worker_budget,
            root_lp_sub_ticks: root_lp_spent,
            nnz: ctx.problems.kernel_model.total_nnz(),
            round_index: round_idx,
            dive_share: mip_policy.search.root_roles.dive_fractional,
            has_incumbent: best_incumbent.is_some(),
            dive_setup_sub_ticks,
            root_stage_cap: mip_policy.search.budgets.root_stage_cap,
        };
        let worker_stop_sub_ticks = worker_budget::par_root_water_fill_stop_caps(
            &role_plan,
            cap_spec,
            global_rem_sub_ticks,
        )
        .map(Arc::<[u64]>::from);
        let env = Arc::new(root_tasks::ParRootEnv {
            ctx: Arc::clone(ctx),
            mip_policy: *mip_policy,
            lowered: Arc::clone(&lowered_arc),
            initial_basis: best_basis.clone(),
            root_primals: steering_primals.clone(),
            incumbent_bound: best_incumbent
                .as_ref()
                .map(|inc| inc.point.objective.clone()),
            round_index: round_idx,
            worker_stage_budget_sub_ticks: base_worker_budget,
            worker_stop_sub_ticks,
            root_lp_sub_ticks: root_lp_spent,
            heur_scheduler: Box::new(heur_scheduler.clone()),
        });

        let solve_id = exec::SolveId::new(u64::from(round_idx) + 1);
        let env_ref = Arc::clone(&env);
        let roles_ref = Arc::new(role_plan);
        let cancel_owned = cancel.cloned();
        let exec_res = execution.execute_epoch(solve_id, cancel, move |wid| {
            let role = roles_ref
                .get(wid.index())
                .copied()
                .unwrap_or(search::RootTaskRole::DiveWorker);
            root_tasks::run_root_worker_task(wid, role, &env_ref, cancel_owned.as_ref())
        });

        let mut worker_outputs: Vec<root_tasks::RootTaskOutput> = match exec_res {
            Ok(list) => list.into_iter().collect::<Result<Vec<_>, _>>()?,
            Err(exec::ExecError::Cancelled { .. }) => {
                return Ok(super::ParRootOutcome::Stopped {
                    reason: clock::StopReason::Cancelled,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray,
                });
            }
            Err(source) => return Err(search::SearchError::Exec { source }),
        };

        if par_pol.canonical_ordinal_merge.is_on() {
            worker_outputs.sort_by_key(|o| o.worker_id);
        }

        let any_worker_hit_stop = worker_outputs.iter().any(|w| w.stopped_by_stop_frame);
        let clock_deltas: Vec<clock::ClockDelta> =
            worker_outputs.iter().map(|w| w.clock_delta).collect();
        global_clock.merge_deltas(clock_deltas);
        let batch_within_stop = !any_worker_hit_stop;

        let mut aux_settlement: Option<(
            basis::AuxSettlement,
            Option<verify::RawReducedCostBundle>,
        )> = None;
        let mut round_cut_loop_settled = false;

        for wout in worker_outputs {
            steering::add_metrics_delta(delta, &wout.metrics_delta);
            // Never poison tree LNS cooldowns with misses from unsettled par_root steering rounds,
            // while still preserving CutoffJump outcomes, LNS hits, and sub-MIP cost samples.
            if wout.role == search::RootTaskRole::DiveWorker {
                let filtered = wout.artifacts.heur_delta.without_lns_misses();
                heur_scheduler.merge_delta(&filtered);
                heur_delta.merge(&filtered);
            } else {
                heur_scheduler.merge_delta(&wout.artifacts.heur_delta);
                heur_delta.merge(&wout.artifacts.heur_delta);
            }

            if batch_within_stop
                && matches!(
                    search::check_budget(mip_policy, global_clock, cancel),
                    clock::CheckOutcome::Continue
                )
            {
                for cand in wout.artifacts.candidates {
                    let cand_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
                    if cand_rem == Some(0) || clock::CancelToken::any_cancelled(cancel) {
                        break;
                    }
                    let evaluated =
                        search::with_optional_stop_frame(det_clock, cand_rem, |active_clk| {
                            node_tasks::incumbent_from_heur_candidate(
                                node_tasks::HeurEvalInput {
                                    ctx,
                                    mip_policy,
                                    incumbent_bound: best_incumbent
                                        .as_ref()
                                        .map(|b| &b.point.objective),
                                    held_limits: exact_held,
                                    found_at_node: 0,
                                    found_work_sub_ticks: global_clock.level_sub_ticks(),
                                    discovery: search::Discovery::new(
                                        heur::ExecutionStage::Root,
                                        metrics::Phase::RootHeuristics,
                                        global_clock.cumulative_sub_ticks(),
                                    ),
                                    cancel,
                                },
                                cand,
                                active_clk,
                            )
                        });
                    let eval_clk = det_clock.take_delta();
                    let eval_sub = eval_clk.sub_ticks();
                    if eval_sub > 0 {
                        delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, eval_sub);
                        global_clock.merge_deltas([eval_clk]);
                    }
                    let eval_budget_ok = matches!(
                        search::check_budget(mip_policy, global_clock, cancel),
                        clock::CheckOutcome::Continue
                    );
                    if !eval_budget_ok {
                        break;
                    }
                    if let Some(rec) = evaluated {
                        let replace = best_incumbent
                            .as_ref()
                            .is_none_or(|prev| rec.point.objective < prev.point.objective);
                        if replace {
                            commit::announce_incumbent(
                                observer,
                                ctx.objective.active_level,
                                &rec,
                                global_clock.cumulative_sub_ticks(),
                            );
                            search::adopt_incumbent(&mut best_incumbent, rec);
                        }
                    }
                }
            }

            if !wout.artifacts.fixings.is_empty() {
                // Best-effort parallel worker fixing merge (duplicates ignored).
                let _ = fixings.merge_fixings(&wout.artifacts.fixings);
            }
            for c in wout.artifacts.separated_cuts {
                // Best-effort cut pool hint; duplicate or full-pool rejections are non-fatal.
                let _ = cut_pool.insert(c);
            }

            match wout.role {
                search::RootTaskRole::CutLoop => {
                    if let Some(out) = wout.lp.lp_outcome {
                        if let Some(sb) = steering::outcome_safe_bound(&out) {
                            let r = ctx.objective.bound_from_safe(sb.value());
                            if best_safe_bound.as_ref().is_none_or(|old| r > *old) {
                                best_safe_bound = Some(r);
                                if batch_within_stop
                                    && matches!(
                                        search::check_budget(mip_policy, global_clock, cancel),
                                        clock::CheckOutcome::Continue
                                    )
                                    && !matches!(
                                        out,
                                        session::LpOutcome::Unsolved {
                                            cause: milp_simplex::solve::Cause::Cancelled,
                                            ..
                                        }
                                    )
                                {
                                    search::report_dual_bound(
                                        observer,
                                        ctx.objective.active_level,
                                        best_safe_bound.as_ref(),
                                        best_incumbent.as_ref().map(|i| &i.point.objective),
                                        global_clock.cumulative_sub_ticks(),
                                    );
                                }
                            }
                        }
                        if matches!(out, session::LpOutcome::Infeasible { verified: true, .. }) {
                            if let clock::CheckOutcome::Stop(reason) =
                                search::check_budget(mip_policy, global_clock, cancel)
                            {
                                return Ok(super::ParRootOutcome::Stopped {
                                    reason,
                                    best_dual_bound: best_safe_bound,
                                    incumbent: best_incumbent,
                                    candidate_ray,
                                });
                            }
                            if !batch_within_stop {
                                return Ok(super::ParRootOutcome::Stopped {
                                    reason: clock::StopReason::WorkLimit,
                                    best_dual_bound: best_safe_bound,
                                    incumbent: best_incumbent,
                                    candidate_ray,
                                });
                            }
                            return Ok(super::ParRootOutcome::Infeasible);
                        }
                        let is_terminal = steering::is_outcome_settled(&out);
                        if is_terminal || !round_cut_loop_settled {
                            if wout.lp.primals.is_some() {
                                steering_primals = wout.lp.primals.clone();
                                if matches!(out, session::LpOutcome::Optimal { .. }) {
                                    settled_primals = wout.lp.primals;
                                }
                            }
                            if wout.lp.basis.is_some() {
                                best_basis = wout.lp.basis;
                                cut_loop_advanced = true;
                            }
                            if wout.lp.lp_session.is_some() {
                                cut_loop_lp = wout.lp.lp_session;
                                cut_loop_advanced = true;
                            }
                            if is_terminal
                                || !last_lp_outcome
                                    .as_ref()
                                    .is_some_and(steering::is_outcome_settled)
                            {
                                last_lp_outcome = Some(out);
                            }
                            if wout.lp.reduced_costs.is_some() {
                                best_reduced_costs = wout.lp.reduced_costs;
                            }
                            if is_terminal {
                                round_cut_loop_settled = true;
                            }
                        }
                    }
                }
                search::RootTaskRole::AuxLp => {
                    if let Some(settle) = wout.lp.aux_settlement
                        && aux_settlement.is_none()
                    {
                        aux_settlement = Some((settle, wout.lp.reduced_costs));
                    }
                }
                search::RootTaskRole::DiveWorker => {}
            }
        }
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, global_clock, cancel)
        {
            return Ok(super::ParRootOutcome::Stopped {
                reason,
                best_dual_bound: best_safe_bound,
                incumbent: best_incumbent,
                candidate_ray,
            });
        }
        if !batch_within_stop {
            return Ok(super::ParRootOutcome::Stopped {
                reason: clock::StopReason::WorkLimit,
                best_dual_bound: best_safe_bound,
                incumbent: best_incumbent,
                candidate_ray,
            });
        }

        // Adopt settled AuxSettlement cleanly if primary was unsettled (`aux_settle_adopt_settled`).
        let primary_settled = last_lp_outcome
            .as_ref()
            .is_some_and(steering::is_outcome_settled);
        if !primary_settled
            && let Some((settlement, aux_rc)) = aux_settlement
            && mip_policy.lp_bridge.aux_settle_adopt_settled.is_on()
        {
            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                return Ok(super::ParRootOutcome::Stopped {
                    reason,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray,
                });
            }
            let global_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
            let settle_cap = settle_cap_from_policy(mip_policy.search.budgets.root_stage_cap);
            let decision = search::with_optional_stop_frame(det_clock, global_rem, |active_clk| {
                completion_working::settle_primary_or_adopt_aux(
                    primary_lp,
                    policy::PositiveCount::const_new(64),
                    settle_cap,
                    Some(settlement),
                    mip_policy.lp_bridge.aux_settle_adopt_settled,
                    cancel,
                    active_clk,
                )
            })?;
            delta.lp_solves = delta.lp_solves.saturating_add(1);
            delta.simplex_pivots = delta
                .simplex_pivots
                .saturating_add(primary_lp.last_solve_pivots());
            let extra_delta = det_clock.take_delta();
            let extra_sub = extra_delta.sub_ticks();
            if extra_sub > 0 {
                delta.add_phase_sub_ticks(metrics::Phase::RootLp, extra_sub);
                delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(extra_sub);
                global_clock.merge_deltas([extra_delta]);
            }

            match decision {
                completion_working::SettleDecision::AdoptedAux(adopted) => {
                    if aux_rc.is_some() {
                        best_reduced_costs = aux_rc;
                    }
                    let bas = adopted.basis;
                    let _ = crate::load_basis_or_cold(primary_lp, &bas)?;
                    best_basis = Some(bas);
                    cut_loop_lp = None;
                    cut_loop_advanced = false;
                    match adopted.outcome {
                        basis::SettledOutcome::Infeasible { .. } => {
                            return Ok(super::ParRootOutcome::Infeasible);
                        }
                        basis::SettledOutcome::Cutoff { bound } => {
                            let r = ctx.objective.bound_from_safe(bound.value());
                            if best_safe_bound.as_ref().is_none_or(|old| r > *old) {
                                best_safe_bound = Some(r);
                                if matches!(
                                    search::check_budget(mip_policy, global_clock, cancel),
                                    clock::CheckOutcome::Continue
                                ) {
                                    search::report_dual_bound(
                                        observer,
                                        ctx.objective.active_level,
                                        best_safe_bound.as_ref(),
                                        best_incumbent.as_ref().map(|i| &i.point.objective),
                                        global_clock.cumulative_sub_ticks(),
                                    );
                                }
                            }
                            last_lp_outcome =
                                Some(session::LpOutcome::Cutoff { safe_bound: bound });
                        }
                        basis::SettledOutcome::Optimal {
                            safe_bound,
                            objective_approx,
                            primal_values,
                        } => {
                            if let Some(sb) = safe_bound {
                                let r = ctx.objective.bound_from_safe(sb.value());
                                if best_safe_bound.as_ref().is_none_or(|old| r > *old) {
                                    best_safe_bound = Some(r);
                                    if matches!(
                                        search::check_budget(mip_policy, global_clock, cancel),
                                        clock::CheckOutcome::Continue
                                    ) {
                                        search::report_dual_bound(
                                            observer,
                                            ctx.objective.active_level,
                                            best_safe_bound.as_ref(),
                                            best_incumbent.as_ref().map(|i| &i.point.objective),
                                            global_clock.cumulative_sub_ticks(),
                                        );
                                    }
                                }
                            }
                            let mut dense_p = vec![0.0_f64; prob.columns().len()];
                            for (slot_u32, val) in primal_values {
                                if let Some(d) = dense_p.get_mut(slot_u32 as usize) {
                                    *d = val;
                                }
                            }
                            settled_primals = Some(dense_p.clone());
                            steering_primals = Some(dense_p.clone());
                            last_lp_outcome = Some(session::LpOutcome::Optimal {
                                objective_approx,
                                safe_bound,
                                primal_dual_verified: safe_bound.is_some(),
                                primal: dense_p,
                            });
                        }
                    }
                }
                completion_working::SettleDecision::PrimaryOptimal {
                    objective_approx,
                    safe_bound,
                    basis,
                } => {
                    if let Some(sb) = safe_bound {
                        let r = ctx.objective.bound_from_safe(sb.value());
                        if best_safe_bound.as_ref().is_none_or(|old| r > *old) {
                            best_safe_bound = Some(r);
                            if matches!(
                                search::check_budget(mip_policy, global_clock, cancel),
                                clock::CheckOutcome::Continue
                            ) {
                                search::report_dual_bound(
                                    observer,
                                    ctx.objective.active_level,
                                    best_safe_bound.as_ref(),
                                    best_incumbent.as_ref().map(|i| &i.point.objective),
                                    global_clock.cumulative_sub_ticks(),
                                );
                            }
                        }
                    }
                    if let Some(rc) = primary_lp.take_reduced_costs() {
                        best_reduced_costs = Some(rc);
                    }
                    if let Some(primal) = primary_lp.primal_iterate() {
                        settled_primals = Some(primal.clone());
                        steering_primals = Some(primal.clone());
                        last_lp_outcome = Some(session::LpOutcome::Optimal {
                            objective_approx,
                            safe_bound,
                            primal_dual_verified: safe_bound.is_some(),
                            primal,
                        });
                    }
                    best_basis = Some(basis);
                    cut_loop_lp = None;
                    cut_loop_advanced = false;
                }
                completion_working::SettleDecision::PrimaryInfeasible { verified } => {
                    if let Some(outcome) = settle_primary_infeasible_outcome(verified) {
                        return Ok(outcome);
                    }
                }
                completion_working::SettleDecision::PrimaryCutoff { safe_bound } => {
                    let r = ctx.objective.bound_from_safe(safe_bound.value());
                    if best_safe_bound.as_ref().is_none_or(|old| r > *old) {
                        best_safe_bound = Some(r);
                        if matches!(
                            search::check_budget(mip_policy, global_clock, cancel),
                            clock::CheckOutcome::Continue
                        ) {
                            search::report_dual_bound(
                                observer,
                                ctx.objective.active_level,
                                best_safe_bound.as_ref(),
                                best_incumbent.as_ref().map(|i| &i.point.objective),
                                global_clock.cumulative_sub_ticks(),
                            );
                        }
                    }
                    last_lp_outcome = Some(session::LpOutcome::Cutoff { safe_bound });
                    cut_loop_lp = None;
                    cut_loop_advanced = false;
                }
                completion_working::SettleDecision::Unsolved(_) => {}
            }
        }

        if last_lp_outcome
            .as_ref()
            .is_some_and(steering::is_outcome_settled)
        {
            break;
        }
    }

    if cut_loop_advanced {
        if let Some(worker_lp) = cut_loop_lp {
            *primary_lp = *worker_lp;
        } else if let Some(ref bas) = best_basis {
            let _ = crate::load_basis_or_cold(primary_lp, bas)?;
        }
    }

    if candidate_ray.is_none()
        && !prob.boxed()
        && matches!(
            last_lp_outcome,
            Some(session::LpOutcome::Optimal {
                safe_bound: None,
                ..
            })
        )
        && let Some(ray) = steering::detect_ray_budgeted(
            ctx,
            held_levels,
            primary_lp.lowered(),
            mip_policy,
            cancel,
            (global_clock, det_clock, delta),
        )?
    {
        candidate_ray = Some(ray.clone());
        if best_incumbent.is_some() {
            return Ok(super::ParRootOutcome::Unbounded {
                ray: Some(ray),
                incumbent: best_incumbent.clone(),
                continuation: Box::new(super::ParRootContinuation {
                    primals: settled_primals,
                    steering_primals,
                    basis: best_basis,
                    safe_bound: best_safe_bound,
                    reduced_costs: best_reduced_costs,
                    incumbent: best_incumbent,
                    candidate_ray,
                }),
            });
        }
    }

    Ok(super::ParRootOutcome::ContinueToCuts(Box::new(
        super::ParRootContinuation {
            primals: settled_primals,
            steering_primals,
            basis: best_basis,
            safe_bound: best_safe_bound,
            reduced_costs: best_reduced_costs,
            incumbent: best_incumbent,
            candidate_ray,
        },
    )))
}

fn settle_primary_infeasible_outcome(verified: bool) -> Option<super::ParRootOutcome> {
    verified.then_some(super::ParRootOutcome::Infeasible)
}

/// Planning budget for `settle_primary_or_adopt_aux`, derived purely from policy so outer
/// global work limits never enter the simplex planning frame (only the stop frame).
pub(super) fn settle_cap_from_policy(
    root_stage_cap: Option<policy::DetBudget>,
) -> policy::DetBudget {
    root_stage_cap
        .map(|c| {
            if c.sub_ticks() == 0 {
                policy::DetBudget::from_sub_ticks(1)
            } else {
                c
            }
        })
        .unwrap_or_else(|| policy::DetBudget::from_sub_ticks(u64::MAX / 4))
}

#[cfg(test)]
mod tests {
    #[test]
    fn primary_infeasible_requires_verified_farkas() {
        assert!(matches!(
            super::settle_primary_infeasible_outcome(true),
            Some(super::super::ParRootOutcome::Infeasible)
        ));
        assert!(super::settle_primary_infeasible_outcome(false).is_none());
    }

    #[test]
    fn detect_ray_budgeted_respects_stop_frame_and_records_root_lp_ticks() {
        use std::sync::Arc;

        use milp_core::problem::{builder, constraint, objective};
        use milp_core::{clock, domain, proof};
        use milp_model::kernel::metrics;
        use milp_model::lp_bridge::direct;
        use milp_model::policy;

        use crate::branch::state;

        let mut mb = builder::Builder::new();
        let x = mb
            .sided(
                milp_core::problem::column::Column::sided(
                    milp_core::problem::column::Side::Finite(0),
                    milp_core::problem::column::Side::Free,
                    milp_core::problem::column::Integrality::Continuous,
                )
                .expect("col"),
            )
            .expect("x");
        mb.add_linear_domain(
            vec![(x, 1)],
            domain::Range::AtLeast(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, -1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lo"));

        // Zero remaining budget skips ray detection completely without advancing clocks.
        let mut zero_pol = policy::MipPolicy::default();
        zero_pol.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(1));
        let mut exhausted_global = clock::GlobalClock::new(zero_pol.execution.family_weights());
        let mut clk0 =
            clock::DetClock::new(clock::WorkerId::MAIN, zero_pol.execution.family_weights());
        clk0.record(clock::CounterFamily::Scan, 1);
        exhausted_global.merge_deltas([clk0.take_delta()]);
        let mut det0 =
            clock::DetClock::new(clock::WorkerId::MAIN, zero_pol.execution.family_weights());
        let mut delta0 = metrics::MetricsDelta::new();
        let ray0 = super::steering::detect_ray_budgeted(
            &ctx,
            proof::HeldLevels::AllEarlier,
            &lowered,
            &zero_pol,
            None,
            (&mut exhausted_global, &mut det0, &mut delta0),
        )
        .expect("ray0");
        assert!(ray0.is_none());
        assert_eq!(
            delta0
                .phase_sub_ticks
                .get(metrics::Phase::RootLp.index())
                .copied(),
            Some(0)
        );

        // With available budget, ray ticks are recorded in RootLp and merged into GlobalClock.
        let pol = policy::MipPolicy::default();
        let mut global = clock::GlobalClock::new(pol.execution.family_weights());
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
        let mut delta = metrics::MetricsDelta::new();
        let ray = super::steering::detect_ray_budgeted(
            &ctx,
            proof::HeldLevels::AllEarlier,
            &lowered,
            &pol,
            None,
            (&mut global, &mut det, &mut delta),
        )
        .expect("ray");
        assert!(ray.is_some());
        let root_lp_ticks = delta
            .phase_sub_ticks
            .get(metrics::Phase::RootLp.index())
            .copied()
            .unwrap_or(0);
        assert_eq!(root_lp_ticks, global.cumulative_sub_ticks());
        assert!(root_lp_ticks > 0);
    }

    #[test]
    fn settle_cap_ignores_global_remaining_and_preserves_prefix_determinism() {
        use std::sync::Arc;

        use milp_core::clock;
        use milp_core::domain;
        use milp_core::problem::{builder, column, constraint, objective};
        use milp_model::lp_bridge::{completion_working, direct, session};
        use milp_model::policy;

        use crate as search;
        use crate::branch::state;

        // `settle_cap_from_policy` depends only on `root_stage_cap`, never on global remaining.
        let unlim_cap = super::settle_cap_from_policy(None);
        assert_eq!(unlim_cap, policy::DetBudget::from_sub_ticks(u64::MAX / 4));
        let stage_cap = policy::DetBudget::from_ticks(512);
        assert_eq!(super::settle_cap_from_policy(Some(stage_cap)), stage_cap);

        let mut mb = builder::Builder::new();
        let x = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).expect("x"))
            .expect("x");
        let y = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).expect("y"))
            .expect("y");
        mb.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 2), (y, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lo"));

        let run_settle = |global_rem: Option<u64>| {
            let pol = policy::MipPolicy::default();
            let mut lp = session::LpSession::from_lowered(Arc::clone(&lowered), pol.lp_bridge);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, pol.execution.family_weights());
            let settle_cap = super::settle_cap_from_policy(pol.search.budgets.root_stage_cap);
            let dec = search::with_optional_stop_frame(&mut clk, global_rem, |active_clk| {
                completion_working::settle_primary_or_adopt_aux(
                    &mut lp,
                    policy::PositiveCount::const_new(64),
                    settle_cap,
                    None,
                    pol.lp_bridge.aux_settle_adopt_settled,
                    None,
                    active_clk,
                )
            })
            .expect("settle");
            (dec, clk.spent_sub_ticks())
        };

        let (dec_unlim, spent_unlim) = run_settle(None);
        assert!(matches!(
            dec_unlim,
            completion_working::SettleDecision::PrimaryOptimal { .. }
        ));
        let l2 = spent_unlim.saturating_mul(2).max(1);
        let (dec_l2, spent_l2) = run_settle(Some(l2));
        assert_eq!(dec_l2, dec_unlim);
        assert_eq!(spent_l2, spent_unlim);

        let (dec_l1, _spent_l1) = run_settle(Some(1));
        assert!(matches!(
            dec_l1,
            completion_working::SettleDecision::Unsolved(milp_simplex::solve::Cause::Budget)
        ));
    }
}
