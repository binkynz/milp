//! Stage 2 of Node 0: root LP lowering, `ParRoot` portfolio, polishing, and pre-cut rounding.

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
use crate::branch::{store, trail};
use crate::{self as search, before_lp, par_root, root_cuts, warm};

mod post_lp;

pub(super) struct ParRootEntry<'a> {
    pub(super) before_lp_fixings: Vec<(problem::column::Id, domain::Side, i64)>,
    pub(super) resumed_lowered: Option<Arc<direct::LoweredModel>>,
    pub(super) resumed_basis: Option<basis::BasisState>,
    pub(super) resumed_lb: Option<number::Rational>,
    pub(super) warm_basis: Option<warm::WarmBasis<'a>>,
    pub(super) pre_lp_seed: Option<Vec<i64>>,
    pub(super) root_prop: Option<Arc<heur::RootPropagationSnapshot>>,
    pub(super) root_heur_spent: u64,
    pub(super) deferred_walk: Option<before_lp::DeferredWalkPlan>,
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
    let km = &ctx.problems.kernel_model;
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
        deferred_walk,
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
        let before = rmut.main_clk.spent_sub_ticks();
        let _ = bas.load(&mut primary_lp, km, rmut.main_clk)?;
        root_delta.add_phase_sub_ticks(
            metrics::Phase::RestartLexHandoff,
            rmut.main_clk.spent_sub_ticks().saturating_sub(before),
        );
    }

    let mut pre_lp_seed = pre_lp_seed;
    let mut deferred_walk = deferred_walk;
    let par_req = par_root::ParRootRequest {
        ctx,
        mip_policy,
        execution: rctx.execution,
        carried_incumbent: rmut.best_incumbent.clone(),
        exact_held: rctx.exact_held,
        held_levels: rctx.held_levels,
        root_prop: root_prop.as_ref(),
        cancel: rctx.cancel,
    };
    let opening_out = {
        let mut par_targets = par_root::ParRootTargets {
            primary_lp: &mut primary_lp,
            cut_pool: rmut.cut_pool,
            fixings: rmut.fixings,
            global_clock: rmut.global_clock,
            det_clock: rmut.main_clk,
            delta: &mut root_delta,
            heur_scheduler: rmut.heur_scheduler,
            heur_delta: rmut.heur_delta,
            observer: &mut *rmut.observer,
        };
        par_root::run_opening_stage(&par_req, &mut par_targets)?
    };
    let par_out = match opening_out {
        par_root::OpeningStageOutcome::Done(out) => out,
        par_root::OpeningStageOutcome::Ready(mut opening) => {
            rmut.global_clock.absorb(rmut.main_clk);
            if opening.dual_bound().is_some()
                && !opening.has_incumbent()
                && rmut.best_incumbent.is_none()
                && mip_policy.heur.enabled.is_on()
                && let Some(deferred) = deferred_walk.take()
                && deferred.remaining_slack_sub_ticks > 0
                && !matches!(
                    search::check_budget(mip_policy, rmut.global_clock, rctx.cancel),
                    clock::CheckOutcome::Stop(_)
                )
            {
                let walk_run = run_deferred_walk_stage(
                    rctx,
                    rmut,
                    deferred,
                    root_prop.as_ref(),
                    pre_lp_seed.as_deref(),
                    None,
                )?;
                if let Some(new_seed) = walk_run.seed {
                    pre_lp_seed = Some(new_seed);
                }
                root_heur_spent = root_heur_spent.saturating_add(walk_run.spent);
                if let Some(inc) = walk_run.incumbent {
                    opening.adopt_incumbent(inc);
                }
                if let Some(ray) = opening.candidate_ray()
                    && rmut.candidate_ray.is_none()
                {
                    *rmut.candidate_ray = Some(ray.clone());
                }
            }
            let mut par_targets = par_root::ParRootTargets {
                primary_lp: &mut primary_lp,
                cut_pool: rmut.cut_pool,
                fixings: rmut.fixings,
                global_clock: rmut.global_clock,
                det_clock: rmut.main_clk,
                delta: &mut root_delta,
                heur_scheduler: rmut.heur_scheduler,
                heur_delta: rmut.heur_delta,
                observer: &mut *rmut.observer,
            };
            par_root::run_rounds_stage(
                &par_req,
                &mut par_targets,
                *opening,
                pre_lp_seed.as_deref(),
            )?
        }
    };

    rmut.global_clock.absorb(rmut.main_clk);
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
                    deferred_walk,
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

    if let Some(ref prims) = lp_primals
        && let Some(early) = post_lp::try_close_integral_root(
            rctx,
            rmut,
            post_lp::IntegralRootState {
                prims,
                root_trail: &root_trail,
                primary_lp: &mut primary_lp,
                root_node: &mut root_node,
                root_lb: &mut root_lb,
                root_rc_raw: root_rc_raw.as_ref(),
                before_lp_fixings: &before_lp_fixings,
            },
            node_allocator,
        )?
    {
        return Ok(ParRootStageOutcome::EarlyReturn(early));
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

    // Fallback when opening LP paused without a dual bound and parallel rounds later settled one:
    // run deferred `WalkRepair` before pre-cut rounding and root cut loops consume the budget.
    if mip_policy.heur.enabled.is_on()
        && rmut.best_incumbent.is_none()
        && let Some(deferred) = deferred_walk.take()
        && deferred.remaining_slack_sub_ticks > 0
        && !matches!(
            search::check_budget(mip_policy, rmut.global_clock, rctx.cancel),
            clock::CheckOutcome::Stop(_)
        )
    {
        let seed_vec = suite_driver.take_pre_lp_seed();
        let root_prop_opt = suite_driver.root_propagation();
        let walk_run = run_deferred_walk_stage(
            rctx,
            rmut,
            deferred,
            root_prop_opt.as_ref(),
            seed_vec.as_deref(),
            None,
        )?;
        suite_driver.set_pre_lp_seed(walk_run.seed.or(seed_vec));
        suite_driver.scheduler = rmut.heur_scheduler.clone();
        root_heur_spent = root_heur_spent.saturating_add(walk_run.spent);
        if let Some(inc) = walk_run.incumbent {
            if let Some(crushed) = crate::commit::crush_incumbent_for_pool(ctx, &inc) {
                suite_driver.pool.insert(km, crushed);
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
            if let (Some(lb), Some(inc_fin)) = (root_lb.as_ref(), rmut.best_incumbent.as_ref())
                && *lb >= inc_fin.point.objective
                && !rctx.has_frac_lazy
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

    // Fast LP-guided pre-cut check so tight-budget solves get an initial incumbent before
    // root cut loops consume the budget.
    if mip_policy.heur.enabled.is_on()
        && rmut.best_incumbent.is_none()
        && let Some(prims) = lp_primals.as_deref().or(steering_primals.as_deref())
        && !matches!(
            search::check_budget(mip_policy, rmut.global_clock, rctx.cancel),
            clock::CheckOutcome::Stop(_)
        )
        && let Some(early) = post_lp::run_pre_cut_rounding_pass(
            rctx,
            rmut,
            post_lp::PreCutRoundingInput {
                prims,
                root_lb: root_lb.as_ref(),
                root_rc_raw: root_rc_raw.as_ref(),
                before_lp_fixings: &before_lp_fixings,
                suite_driver: &mut suite_driver,
                primary_lp: &mut primary_lp,
                root_heur_spent: &mut root_heur_spent,
            },
        )?
    {
        return Ok(ParRootStageOutcome::EarlyReturn(early));
    }

    if rctx.schedule.cut_schedule == super::RootCutSchedule::DeferToNextSlice {
        return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
            post_lp::build_deferred_cuts_outcome(
                rctx,
                rmut,
                post_lp::DeferredCutsState {
                    before_lp_fixings,
                    lowered,
                    lp_primals,
                    steering_primals,
                    root_basis,
                    root_lb,
                    root_rc_raw,
                    root_heur_spent,
                    primary_lp,
                    root_trail,
                    suite_driver,
                },
            ),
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

struct DeferredWalkRun {
    spent: u64,
    seed: Option<Vec<i64>>,
    incumbent: Option<search::IncumbentRecord>,
}

fn run_deferred_walk_stage(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    deferred: before_lp::DeferredWalkPlan,
    root_prop: Option<&Arc<heur::RootPropagationSnapshot>>,
    pre_lp_seed: Option<&[i64]>,
    outer_cap_sub_ticks: Option<u64>,
) -> Result<DeferredWalkRun, search::SearchError> {
    let ctx = rctx.ctx;
    let mip_policy = rctx.mip_policy;
    let active_level = ctx.objective.active_level;
    let walk_out = before_lp::BeforeLpGate::execute_deferred_walk(
        before_lp::DeferredWalkExecRequest {
            ctx,
            mip_policy,
            execution: rctx.execution,
            deferred,
            root_prop,
            pre_lp_seed,
            exact_held: rctx.exact_held,
            ablation: rmut.heur_scheduler.ablation_overrides(),
            outer_cap_sub_ticks,
            cancel: rctx.cancel,
        },
        rmut.global_clock,
    )?;
    let walk_spent = parallel::delta_root_heur_spent(&walk_out.delta);
    rmut.global_metrics.merge_delta(&walk_out.delta);
    rmut.heur_scheduler.merge_delta(&walk_out.heur_delta);
    rmut.heur_delta.merge(&walk_out.heur_delta);
    let mut accepted = None;
    if let Some(inc) = walk_out.best_candidate
        && matches!(
            search::check_budget(mip_policy, rmut.global_clock, rctx.cancel),
            clock::CheckOutcome::Continue
        )
    {
        budgets::record_verified_incumbent(rmut.verified_incumbents, inc.clone());
        if budgets::is_better_incumbent(ctx, &inc, rmut.best_incumbent.as_ref()) {
            rmut.observer
                .on_event(&search::SearchEvent::IncumbentAccepted {
                    level: active_level,
                    objective: inc.point.objective.clone(),
                    source: inc.point.source,
                    cumulative_sub_ticks: rmut.global_clock.cumulative_sub_ticks(),
                });
            search::adopt_incumbent(rmut.best_incumbent, inc.clone());
            accepted = Some(inc);
        }
    }
    Ok(DeferredWalkRun {
        spent: walk_spent,
        seed: walk_out.pre_lp_seed,
        incumbent: accepted,
    })
}
