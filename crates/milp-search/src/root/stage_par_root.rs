//! Stage 2 of Node 0: root LP lowering, `ParRoot` portfolio, polishing, and pre-cut rounding.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::{clock, domain, problem, space};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{lp_cost, metrics};
use milp_model::lp_bridge::{basis, direct, session, verify};

use super::budgets;
use super::heur_init;
use super::heur_pass;
use super::parallel;
use crate::branch::{eval, store, trail};
use crate::{self as search, node_tasks, par_root, root_cuts};

pub(super) struct ParRootEntry<'a> {
    pub(super) before_lp_fixings: Vec<(problem::column::Id, domain::Side, i64)>,
    pub(super) resumed_lowered: Option<Arc<direct::LoweredModel>>,
    pub(super) resumed_basis: Option<basis::BasisState>,
    pub(super) resumed_lb: Option<number::Rational>,
    pub(super) warm_basis: Option<&'a basis::BasisState>,
    pub(super) pre_lp_seed: Option<Vec<i64>>,
    pub(super) root_prop: Option<Arc<heur::RootPropagationSnapshot>>,
    pub(super) root_heur_spent: u64,
}

pub(super) struct Stage3Entry {
    pub(super) before_lp_fixings: Vec<(problem::column::Id, domain::Side, i64)>,
    pub(super) lowered: Arc<direct::LoweredModel>,
    pub(super) primary_lp: Box<session::LpSession>,
    pub(super) root_trail: trail::BranchTrail,
    pub(super) lp_primals: Option<Vec<f64>>,
    pub(super) steering_primals: Option<Vec<f64>>,
    pub(super) root_basis: Option<basis::BasisState>,
    pub(super) root_lb: Option<number::Rational>,
    pub(super) root_rc_raw: Option<verify::RawReducedCostBundle>,
    pub(super) root_node: store::StoredNode,
    pub(super) suite_driver: Box<heur::suite::HeurSuite>,
    pub(super) root_heur_spent: u64,
}

pub(super) enum ParRootStageOutcome {
    ContinueToCuts(Box<Stage3Entry>),
    EarlyReturn(Box<super::RootStageOutcome>),
}

pub(super) fn run_stage_par_root(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    entry: ParRootEntry<'_>,
    node_allocator: &mut store::NodeAllocator,
) -> Result<ParRootStageOutcome, search::SearchError> {
    let ctx = rctx.ctx;
    let mip_policy = rctx.mip_policy;
    let prob = &ctx.problems.problem;
    let km = &ctx.problems.kernel_model;
    let st = &ctx.problems.structure;
    let active_level = ctx.objective.active_level;

    let ParRootEntry {
        before_lp_fixings,
        resumed_lowered,
        resumed_basis,
        resumed_lb,
        warm_basis,
        pre_lp_seed,
        root_prop,
        mut root_heur_spent,
    } = entry;

    // Stage 2: Build Root LP session + run ParRoot portfolio.
    rmut.observer.on_event(&search::SearchEvent::StageEntered {
        stage: search::DriverStage::ParRoot,
        level: active_level,
    });
    let mut root_delta = metrics::MetricsDelta::new();
    let mut root_trail = trail::BranchTrail::from_model(km);
    if !budgets::apply_before_lp_fixings_to_trail(&mut root_trail, &before_lp_fixings)? {
        return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
            super::RootStageOutcome::Infeasible,
        )));
    }

    let lowered = match resumed_lowered {
        Some(low) => low,
        None => Arc::new(direct::lower_kernel_model(km)?),
    };
    let mut primary_lp =
        session::LpSession::from_lowered(Arc::clone(&lowered), mip_policy.lp_bridge);
    if ctx.objective.active_slot > 0 {
        primary_lp.activate_objective(ctx.objective.active_slot)?;
    }
    if let Some(ref bas) = resumed_basis {
        let _ = crate::load_basis_or_cold(&mut primary_lp, bas)?;
    } else if let Some(bas) = warm_basis {
        let _ = crate::load_basis_or_cold(&mut primary_lp, bas)?;
    }

    let par_out = par_root::run_par_root_with_pre_lp_seed(
        par_root::ParRootRequest {
            ctx,
            mip_policy,
            execution: rctx.execution,
            carried_incumbent: rmut.best_incumbent.clone(),
            exact_held: rctx.exact_held,
            held_levels: rctx.held_levels,
            cancel: rctx.cancel,
        },
        par_root::ParRootTargets {
            primary_lp: &mut primary_lp,
            cut_pool: rmut.cut_pool,
            fixings: rmut.fixings,
            global_clock: rmut.global_clock,
            det_clock: rmut.main_clk,
            delta: &mut root_delta,
            heur_scheduler: rmut.heur_scheduler,
            heur_delta: rmut.heur_delta,
            observer: &mut *rmut.observer,
        },
        pre_lp_seed.as_deref(),
    )?;

    let clk_delta = rmut.main_clk.take_delta();
    rmut.global_clock.merge_deltas([clk_delta]);
    root_heur_spent = root_heur_spent.saturating_add(parallel::delta_root_heur_spent(&root_delta));
    rmut.global_metrics.merge_delta(&root_delta);

    let (lp_primals, steering_primals, root_basis, mut root_lb, root_rc_raw) = match par_out {
        par_root::ParRootOutcome::Infeasible => {
            return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
                super::RootStageOutcome::Infeasible,
            )));
        }
        par_root::ParRootOutcome::Unbounded {
            ray,
            incumbent,
            continuation,
        } => {
            if let Some(ref inc) = incumbent {
                budgets::record_verified_incumbent(rmut.verified_incumbents, inc.clone());
            }
            *rmut.best_incumbent =
                budgets::merge_best_incumbent_for_ctx(ctx, rmut.best_incumbent.take(), incumbent);
            if ray.is_some() {
                *rmut.candidate_ray = ray;
            } else if continuation.candidate_ray.is_some() {
                *rmut.candidate_ray = continuation.candidate_ray;
            }
            if let Some(ref inc) = *rmut.best_incumbent
                && let Some(ref cand_ray) = *rmut.candidate_ray
                && let Some(orig_ray) = heur_pass::try_certify_unbounded_at_incumbent(
                    ctx,
                    active_level,
                    Some(cand_ray),
                    inc,
                    rctx.held_levels,
                    (mip_policy, rctx.cancel),
                    (rmut.main_clk, rmut.global_clock),
                )?
            {
                return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
                    super::RootStageOutcome::Unbounded {
                        ray: Some(orig_ray),
                        incumbent: Some(inc.clone()),
                    },
                )));
            }
            let merged_lb = budgets::merge_best_bound(resumed_lb, continuation.safe_bound);
            (
                continuation.primals,
                continuation.steering_primals,
                continuation.basis,
                merged_lb,
                continuation.reduced_costs,
            )
        }
        par_root::ParRootOutcome::Stopped {
            reason,
            best_dual_bound,
            incumbent,
            candidate_ray: par_ray,
        } => {
            if par_ray.is_some() {
                *rmut.candidate_ray = par_ray;
            }
            let merged_inc =
                budgets::merge_best_incumbent_for_ctx(ctx, rmut.best_incumbent.take(), incumbent);
            let merged_lb = budgets::merge_best_bound(resumed_lb, best_dual_bound);
            if !matches!(
                reason,
                clock::StopReason::WorkLimit | clock::StopReason::Cancelled
            ) && matches!(
                search::check_budget(mip_policy, rmut.global_clock, rctx.cancel),
                clock::CheckOutcome::Continue
            ) {
                search::report_dual_bound(
                    rmut.observer,
                    active_level,
                    merged_lb.as_ref(),
                    merged_inc.as_ref().map(|i| &i.point.objective),
                    rmut.global_clock.cumulative_sub_ticks(),
                );
            }
            let partial_basis = primary_lp.capture_basis(basis::CaptureWeights::from(
                mip_policy.search.lex_hold.carry_warm_basis,
            ));
            let suspended = Some(Box::new(super::SuspendedRootStage {
                point: super::types::RootResumePoint::ParRoot {
                    before_lp_fixings,
                    lowered: Some(lowered),
                    root_basis: Some(partial_basis),
                    root_lb: merged_lb.clone(),
                    root_heur_spent,
                },
                incumbent: merged_inc.clone(),
                completion: std::mem::take(rmut.resumed_completion),
                candidate_ray: rmut.candidate_ray.clone(),
            }));
            return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
                super::RootStageOutcome::Stopped {
                    reason,
                    best_dual_bound: merged_lb,
                    incumbent: merged_inc,
                    root_reduced_costs: None,
                    suspended,
                    candidate_ray: rmut.candidate_ray.clone(),
                },
            )));
        }
        par_root::ParRootOutcome::ContinueToCuts(cont) => {
            if cont.candidate_ray.is_some() {
                *rmut.candidate_ray = cont.candidate_ray;
            }
            if let Some(ref inc) = cont.incumbent {
                budgets::record_verified_incumbent(rmut.verified_incumbents, inc.clone());
            }
            *rmut.best_incumbent = budgets::merge_best_incumbent_for_ctx(
                ctx,
                rmut.best_incumbent.take(),
                cont.incumbent,
            );
            if let Some(ref inc) = *rmut.best_incumbent
                && let Some(ref ray) = *rmut.candidate_ray
                && let Some(orig_ray) = heur_pass::try_certify_unbounded_at_incumbent(
                    ctx,
                    active_level,
                    Some(ray),
                    inc,
                    rctx.held_levels,
                    (mip_policy, rctx.cancel),
                    (rmut.main_clk, rmut.global_clock),
                )?
            {
                return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
                    super::RootStageOutcome::Unbounded {
                        ray: Some(orig_ray),
                        incumbent: Some(inc.clone()),
                    },
                )));
            }
            let merged_lb = budgets::merge_best_bound(resumed_lb, cont.safe_bound);
            (
                cont.primals,
                cont.steering_primals,
                cont.basis,
                merged_lb,
                cont.reduced_costs,
            )
        }
    };

    // This slice's root solve; a cheaper warm re-solve never lowers a carried
    // cold measurement, while fast sifted cold roots preserve an un-starved anchor.
    let measured_root_lp = rmut.global_metrics.phase_sub_ticks(metrics::Phase::RootLp);
    let anchor_root_lp = primary_lp.last_solve_anchor_sub_ticks(measured_root_lp);
    rmut.global_metrics
        .merge_lp_cost(lp_cost::LpCostRecord::measured_anchored(
            measured_root_lp,
            anchor_root_lp,
            km.total_nnz(),
        ));
    let empty_f64: BTreeMap<problem::column::Id, f64> = BTreeMap::new();
    let empty_u64: BTreeMap<problem::column::Id, u64> = BTreeMap::new();
    let mut polish_delta = metrics::MetricsDelta::new();
    root_cuts::purge::polish_root_lp_dual_bound(
        ctx,
        mip_policy,
        &mut primary_lp,
        rmut.best_incumbent.as_ref().map(|i| &i.point.objective),
        &mut root_lb,
        (rmut.main_clk, rmut.global_clock, &mut polish_delta),
        rctx.cancel,
    );
    rmut.global_metrics.merge_delta(&polish_delta);
    if matches!(
        search::check_budget(mip_policy, rmut.global_clock, rctx.cancel),
        clock::CheckOutcome::Continue
    ) {
        search::report_dual_bound(
            rmut.observer,
            active_level,
            root_lb.as_ref(),
            rmut.best_incumbent.as_ref().map(|i| &i.point.objective),
            rmut.global_clock.cumulative_sub_ticks(),
        );
    }

    let root_node_id = space::node::NodeId::new(0, 0);
    let mut root_node = store::StoredNode::root(root_node_id, 0);
    root_node.bound.lower = root_lb.clone();
    root_node.payload.basis = root_basis.clone();

    if let Some(ref prims) = lp_primals {
        let fracs =
            eval::collect_fractional_candidates(prob, &root_trail, prims, &empty_f64, &empty_u64);
        if fracs.is_empty() {
            let own_lower_proven = if root_lb.is_some() {
                eval::LeafClosureProof::Proven
            } else {
                eval::LeafClosureProof::Unproved
            };
            let int_req = eval::IntegralNodeRequest {
                ctx,
                node: &root_node,
                lp_policy: mip_policy.lp_bridge,
                incumbent_bound: rmut.best_incumbent.as_ref().map(|i| &i.point.objective),
                incumbent_rank: None,
                held_limits: rctx.exact_held,
                node_lower: root_lb.as_ref(),
                own_lower_proven,
                objective_approx: 0.0,
                cancel: rctx.cancel,
            };
            let eval_rem = search::remaining_work_sub_ticks(mip_policy, rmut.global_clock);
            let eval_disp = if eval_rem == Some(0) {
                None
            } else {
                Some(search::with_optional_stop_frame(
                    rmut.main_clk,
                    eval_rem,
                    |active_clk| {
                        eval::evaluate_integral_node(
                            int_req,
                            prims,
                            &root_trail,
                            &mut primary_lp,
                            Some(rmut.cut_pool),
                            node_allocator,
                            active_clk,
                        )
                    },
                )?)
            };
            if let Some(eval::IntegralNodeDisposition::Accepted {
                incumbent,
                closure_proof,
                ..
            }) = eval_disp
            {
                let d = rmut.main_clk.take_delta();
                rmut.global_clock.merge_deltas([d]);
                if matches!(
                    search::check_budget(mip_policy, rmut.global_clock, rctx.cancel),
                    clock::CheckOutcome::Continue
                ) && let Some(inc) = node_tasks::incumbent_from_eval_candidate(
                    ctx,
                    &incumbent.candidate,
                    heur::CandidateSource::Rounding,
                    None,
                    0,
                    rmut.global_clock.level_sub_ticks(),
                    search::Discovery::new(
                        heur::ExecutionStage::Root,
                        metrics::Phase::RootLp,
                        rmut.global_clock.cumulative_sub_ticks(),
                    ),
                ) {
                    let obj_rat = inc.point.objective.clone();
                    budgets::record_verified_incumbent(rmut.verified_incumbents, inc.clone());
                    if budgets::is_better_incumbent(ctx, &inc, rmut.best_incumbent.as_ref()) {
                        rmut.observer
                            .on_event(&search::SearchEvent::IncumbentAccepted {
                                level: active_level,
                                objective: obj_rat,
                                source: inc.point.source,
                                cumulative_sub_ticks: rmut.global_clock.cumulative_sub_ticks(),
                            });
                        search::adopt_incumbent(rmut.best_incumbent, inc);
                    }
                    if let Some(ref inc_fin) = *rmut.best_incumbent
                        && let Some(ref ray) = *rmut.candidate_ray
                        && let Some(orig_ray) = heur_pass::try_certify_unbounded_at_incumbent(
                            ctx,
                            active_level,
                            Some(ray),
                            inc_fin,
                            rctx.held_levels,
                            (mip_policy, rctx.cancel),
                            (rmut.main_clk, rmut.global_clock),
                        )?
                    {
                        return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
                            super::RootStageOutcome::Unbounded {
                                ray: Some(orig_ray),
                                incumbent: Some(inc_fin.clone()),
                            },
                        )));
                    }
                    let mut polish_delta2 = metrics::MetricsDelta::new();
                    root_cuts::purge::polish_root_lp_dual_bound(
                        ctx,
                        mip_policy,
                        &mut primary_lp,
                        rmut.best_incumbent.as_ref().map(|i| &i.point.objective),
                        &mut root_lb,
                        (rmut.main_clk, rmut.global_clock, &mut polish_delta2),
                        rctx.cancel,
                    );
                    rmut.global_metrics.merge_delta(&polish_delta2);
                    if closure_proof == eval::LeafClosureProof::Proven
                        && root_lb.is_none()
                        && !rctx.has_frac_lazy
                        && let Some(ref inc_fin) = *rmut.best_incumbent
                    {
                        root_lb = Some(inc_fin.point.objective.clone());
                    }
                    root_node.bound.lower = root_lb.clone();
                    if let Some(ref inc_fin) = *rmut.best_incumbent
                        && root_lb
                            .as_ref()
                            .is_some_and(|lb| *lb >= inc_fin.point.objective)
                    {
                        return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
                            super::RootStageOutcome::Optimal {
                                dual_bound: inc_fin.point.objective.clone(),
                                incumbent: inc_fin.clone(),
                                root_reduced_costs: heur_pass::build_safe_reduced_cost_table(
                                    ctx,
                                    root_rc_raw.as_ref(),
                                    rmut.fixings,
                                    &before_lp_fixings,
                                ),
                            },
                        )));
                    }
                }
            }
        }
    }

    if rctx.schedule.cut_schedule != super::RootCutSchedule::DeferToNextSlice
        && !rctx.has_frac_lazy
        && let (Some(lb), Some(inc)) = (&root_lb, rmut.best_incumbent.as_ref())
        && *lb >= inc.point.objective
    {
        return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
            super::RootStageOutcome::Optimal {
                dual_bound: inc.point.objective.clone(),
                incumbent: inc.clone(),
                root_reduced_costs: heur_pass::build_safe_reduced_cost_table(
                    ctx,
                    root_rc_raw.as_ref(),
                    rmut.fixings,
                    &before_lp_fixings,
                ),
            },
        )));
    }

    let mut suite_driver = heur_init::init_root_heur_suite(
        ctx,
        mip_policy,
        rmut.heur_scheduler,
        heur_init::RootHeurSeed {
            lowered: &lowered,
            root_basis: root_basis.as_ref(),
            root_point: lp_primals.clone().or_else(|| steering_primals.clone()),
            best_incumbent: rmut.best_incumbent.as_ref(),
            root_prop,
        },
    );
    suite_driver.set_pre_lp_seed(pre_lp_seed);

    // Fast LP-guided pre-cut check so tight-budget solves get an initial incumbent before
    // root cut loops consume the budget.
    if mip_policy.heur.enabled.is_on()
        && rmut.best_incumbent.is_none()
        && let Some(prims) = lp_primals.as_deref().or(steering_primals.as_deref())
        && !matches!(
            search::check_budget(mip_policy, rmut.global_clock, rctx.cancel),
            clock::CheckOutcome::Stop(_)
        )
    {
        let pre_cut_cap = budgets::pre_cut_heur_cap_sub(
            km,
            mip_policy.execution.family_weights(),
            rctx.root_stage_cap_sub,
        );
        let fast_rules: &[heur::RuleFamily] = &[heur::RuleFamily::Rounding];
        // One measured completion attempt for rounded skeletons, bounded by the
        // LP-bridge completion ceiling so giant root LPs never burn an entire budget
        // on one pre-cut completion (independent of `heur.submip`).
        let pre_cut_comp_cap = if rctx.root_stage_cap_sub.is_none() {
            suite_driver
                .completion_attempt_cap_sub(km, rmut.global_metrics)
                .min(budgets::root_completion_cap_sub(&mip_policy.lp_bridge))
        } else {
            0
        };
        let relaxed_pre = space::Relaxed::new(prims.to_vec());
        let pre_regime = budgets::root_heur_regime(
            root_lb.as_ref(),
            rmut.best_incumbent.as_ref(),
            rmut.global_metrics,
            rmut.heur_scheduler,
        );
        let (_, spent) = heur_pass::run_root_heur_pass(
            &heur_pass::RootHeurPassContext {
                ctx,
                mip_policy,
                km,
                st,
                relaxation: Some(&relaxed_pre),
                exact_held: rctx.exact_held,
                search_regime: pre_regime,
                pass_cap: pre_cut_cap,
                completion_headroom_cap: pre_cut_comp_cap,
                selected_rules: fast_rules,
                cancel: rctx.cancel,
            },
            heur_pass::RootIncumbentTargets {
                suite: &mut suite_driver,
                heur_scheduler: rmut.heur_scheduler,
                heur_delta: rmut.heur_delta,
                best: rmut.best_incumbent,
                verified: rmut.verified_incumbents,
                observer: &mut *rmut.observer,
            },
            Some(&mut primary_lp),
            (rmut.global_clock, rmut.global_metrics, rmut.main_clk),
        )?;
        root_heur_spent = root_heur_spent.saturating_add(spent);
        if let Some(ref inc) = *rmut.best_incumbent
            && let Some(ref ray) = *rmut.candidate_ray
            && let Some(orig_ray) = heur_pass::try_certify_unbounded_at_incumbent(
                ctx,
                active_level,
                Some(ray),
                inc,
                rctx.held_levels,
                (mip_policy, rctx.cancel),
                (rmut.main_clk, rmut.global_clock),
            )?
        {
            return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
                super::RootStageOutcome::Unbounded {
                    ray: Some(orig_ray),
                    incumbent: Some(inc.clone()),
                },
            )));
        }
        if let (Some(lb), Some(inc)) = (&root_lb, rmut.best_incumbent.as_ref())
            && *lb >= inc.point.objective
            && !rctx.has_frac_lazy
        {
            return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
                super::RootStageOutcome::Optimal {
                    dual_bound: inc.point.objective.clone(),
                    incumbent: inc.clone(),
                    root_reduced_costs: heur_pass::build_safe_reduced_cost_table(
                        ctx,
                        root_rc_raw.as_ref(),
                        rmut.fixings,
                        &before_lp_fixings,
                    ),
                },
            )));
        }
    }

    if rctx.schedule.cut_schedule == super::RootCutSchedule::DeferToNextSlice {
        let rc_table = heur_pass::build_safe_reduced_cost_table(
            ctx,
            root_rc_raw.as_ref(),
            rmut.fixings,
            &before_lp_fixings,
        );
        let suspended = Some(Box::new(super::SuspendedRootStage {
            point: super::types::RootResumePoint::RootCuts {
                before_lp_fixings,
                lowered,
                lp_primals,
                steering_primals,
                root_basis,
                root_lb: root_lb.clone(),
                root_rc_raw,
                root_heur_spent,
                cut_session: Some(Box::new(super::types::ResumableRootCutSession {
                    primary_lp: Box::new(primary_lp),
                    root_trail,
                    cut_loop_state: None,
                })),
            },
            incumbent: rmut.best_incumbent.clone(),
            completion: suite_driver.take_completion_account(),
            candidate_ray: rmut.candidate_ray.clone(),
        }));
        return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
            super::RootStageOutcome::Stopped {
                reason: clock::StopReason::WorkLimit,
                best_dual_bound: root_lb,
                incumbent: rmut.best_incumbent.clone(),
                root_reduced_costs: rc_table,
                suspended,
                candidate_ray: rmut.candidate_ray.clone(),
            },
        )));
    }

    Ok(ParRootStageOutcome::ContinueToCuts(Box::new(Stage3Entry {
        before_lp_fixings,
        lowered,
        primary_lp: Box::new(primary_lp),
        root_trail,
        lp_primals,
        steering_primals,
        root_basis,
        root_lb,
        root_rc_raw,
        root_node,
        suite_driver,
        root_heur_spent,
    })))
}
