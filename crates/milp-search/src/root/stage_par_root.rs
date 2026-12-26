//! Stage 2 of Node 0: root LP lowering, `ParRoot` portfolio, polishing, and pre-cut rounding.

use std::sync::Arc;

use milp_core::{clock, domain, problem, space};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{lp_cost, metrics};
use milp_model::lp_bridge::{basis, direct, session, verify};

use super::budgets;
use super::heur_init;
use super::parallel;
use crate::branch::{store, trail};
use crate::{self as search, before_lp, par_root, warm};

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
    pub(super) suite_driver: Box<heur::suite::HeurSuite>,
    pub(super) root_heur_spent: u64,
}

pub(super) enum ParRootStageOutcome {
    ContinueToCuts(Box<Stage3Entry>, Box<store::StoredNode>),
    EarlyReturn(Box<super::RootStageOutcome>),
}

/// Node 0 as the root relaxation is first stored, with its bound and basis.
pub(super) fn root_node(
    root_lb: Option<&number::Rational>,
    root_basis: Option<&basis::BasisState>,
) -> store::StoredNode {
    let mut node = store::StoredNode::root(space::node::NodeId::new(0, 0), 0);
    node.bound.lower = root_lb.cloned();
    node.payload.basis = root_basis.cloned();
    node
}

/// Root LP and pre-LP carry-over that the portfolio and the deferred walk advance.
struct OpenRoot {
    before_lp_fixings: Vec<(problem::column::Id, domain::Side, i64)>,
    lowered: Arc<direct::LoweredModel>,
    primary_lp: Box<session::LpSession>,
    root_trail: trail::BranchTrail,
    root_prop: Option<Arc<heur::RootPropagationSnapshot>>,
    pre_lp_seed: Option<Vec<i64>>,
    deferred_walk: Option<before_lp::DeferredWalkPlan>,
    root_heur_spent: u64,
}

pub(super) fn run_stage_par_root(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    mut entry: ParRootEntry<'_>,
    node_allocator: &mut store::NodeAllocator,
) -> Result<ParRootStageOutcome, search::SearchError> {
    let ctx = rctx.ctx;
    // Stage 2: Build Root LP session + run ParRoot portfolio.
    rmut.observer.on_event(&search::SearchEvent::StageEntered {
        stage: search::DriverStage::ParRoot,
        level: ctx.objective.active_level,
    });
    let resumed_lb = entry.resumed_lb.take();
    let mut root_delta = metrics::MetricsDelta::new();
    let Some(mut root) = open_root(rctx, rmut, entry, &mut root_delta)? else {
        return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
            super::RootStageOutcome::Infeasible,
        )));
    };
    let par_out = run_portfolio(rctx, rmut, &mut root, &mut root_delta)?;
    rmut.global_clock.absorb(rmut.main_clk);
    root.root_heur_spent = root
        .root_heur_spent
        .saturating_add(parallel::delta_root_heur_spent(&root_delta));
    rmut.global_metrics.merge_delta(&root_delta);

    let mut relax = match par_out {
        par_root::ParRootOutcome::Infeasible => {
            return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
                super::RootStageOutcome::Infeasible,
            )));
        }
        par_root::ParRootOutcome::Unbounded {
            ray,
            incumbent,
            mut continuation,
        } => {
            continuation.incumbent = incumbent;
            if ray.is_some() {
                continuation.candidate_ray = ray;
            }
            continuation
        }
        par_root::ParRootOutcome::Stopped {
            reason,
            best_dual_bound,
            incumbent,
            candidate_ray,
        } => {
            if candidate_ray.is_some() {
                *rmut.candidate_ray = candidate_ray;
            }
            let merged_lb = budgets::merge_best_bound(resumed_lb, best_dual_bound);
            return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
                suspend_par_root(rctx, rmut, root, reason, merged_lb, incumbent),
            )));
        }
        par_root::ParRootOutcome::ContinueToCuts(continuation) => continuation,
    };
    if let Some(out) = adopt_portfolio(rctx, rmut, &mut relax)? {
        return Ok(ParRootStageOutcome::EarlyReturn(Box::new(out)));
    }
    let mut root_lb = budgets::merge_best_bound(resumed_lb, relax.safe_bound.take());
    record_root_lp_cost(rctx, rmut, &root.primary_lp);
    rmut.polish_dual_bound(rctx, &mut root.primary_lp, &mut root_lb);
    rmut.report_dual_bound(rctx, root_lb.as_ref());

    let mut root_node = root_node(root_lb.as_ref(), relax.basis.as_ref());
    if let Some(ref prims) = relax.primals
        && let Some(early) = post_lp::try_close_integral_root(
            rctx,
            rmut,
            post_lp::IntegralRootState {
                prims,
                root_trail: &root.root_trail,
                primary_lp: &mut root.primary_lp,
                root_node: &mut root_node,
                root_lb: &mut root_lb,
                root_rc_raw: relax.reduced_costs.as_ref(),
                before_lp_fixings: &root.before_lp_fixings,
            },
            node_allocator,
        )?
    {
        return Ok(ParRootStageOutcome::EarlyReturn(early));
    }

    enter_cuts(rctx, rmut, root, *relax, (root_lb, root_node))
}

/// Lowers the root relaxation and loads its warm basis. Returns `None` when the implied fixings
/// are infeasible.
fn open_root(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    entry: ParRootEntry<'_>,
    root_delta: &mut metrics::MetricsDelta,
) -> Result<Option<OpenRoot>, search::SearchError> {
    let km = &rctx.ctx.problems.kernel_model;
    let active_slot = rctx.ctx.objective.active_slot;
    let mut root_trail = trail::BranchTrail::from_model(km);
    if !budgets::apply_before_lp_fixings_to_trail(&mut root_trail, &entry.before_lp_fixings)? {
        return Ok(None);
    }

    let lowered = match entry.resumed_lowered {
        Some(low) => low,
        None => Arc::new(direct::lower_kernel_model(km)?),
    };
    let mut primary_lp = Box::new(session::LpSession::from_lowered(
        Arc::clone(&lowered),
        rctx.mip_policy.lp_bridge,
    ));
    if active_slot > 0 {
        primary_lp.activate_objective(active_slot)?;
    }
    if let Some(ref bas) = entry.resumed_basis {
        let _ = crate::load_basis_or_cold(&mut primary_lp, bas)?;
    } else if let Some(bas) = entry.warm_basis {
        let before = rmut.main_clk.spent_sub_ticks();
        let _ = bas.load(&mut primary_lp, km, rmut.main_clk)?;
        root_delta.add_phase_sub_ticks(
            metrics::Phase::RestartLexHandoff,
            rmut.main_clk.spent_sub_ticks().saturating_sub(before),
        );
    }

    Ok(Some(OpenRoot {
        before_lp_fixings: entry.before_lp_fixings,
        lowered,
        primary_lp,
        root_trail,
        root_prop: entry.root_prop,
        pre_lp_seed: entry.pre_lp_seed,
        deferred_walk: entry.deferred_walk,
        root_heur_spent: entry.root_heur_spent,
    }))
}

/// Portfolio targets over the root's shared state, its LP, and this stage's metrics.
fn par_targets<'t>(
    rmut: &'t mut super::RootStageMut<'_>,
    primary_lp: &'t mut session::LpSession,
    delta: &'t mut metrics::MetricsDelta,
) -> par_root::ParRootTargets<'t> {
    par_root::ParRootTargets {
        primary_lp,
        cut_pool: rmut.cut_pool,
        fixings: rmut.fixings,
        global_clock: rmut.global_clock,
        det_clock: rmut.main_clk,
        delta,
        heur_scheduler: rmut.heur_scheduler,
        heur_delta: rmut.heur_delta,
        observer: &mut *rmut.observer,
    }
}

/// Runs the opening LP, the deferred walk once a dual bound exists, and the parallel rounds.
fn run_portfolio(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    root: &mut OpenRoot,
    root_delta: &mut metrics::MetricsDelta,
) -> Result<par_root::ParRootOutcome, search::SearchError> {
    let root_prop = root.root_prop.clone();
    let par_req = par_root::ParRootRequest {
        ctx: rctx.ctx,
        mip_policy: rctx.mip_policy,
        execution: rctx.execution,
        carried_incumbent: rmut.best_incumbent.clone(),
        exact_held: rctx.exact_held,
        held_levels: rctx.held_levels,
        root_prop: root_prop.as_ref(),
        cancel: rctx.cancel,
    };
    let mut targets = par_targets(rmut, &mut root.primary_lp, root_delta);
    let mut opening = match par_root::run_opening_stage(&par_req, &mut targets)? {
        par_root::OpeningStageOutcome::Done(out) => return Ok(out),
        par_root::OpeningStageOutcome::Ready(opening) => opening,
    };
    rmut.global_clock.absorb(rmut.main_clk);
    if opening.dual_bound().is_some()
        && !opening.has_incumbent()
        && let Some(deferred) = take_deferred_walk(rctx, rmut, &mut root.deferred_walk)
    {
        let walk_run = run_deferred_walk_stage(
            rctx,
            rmut,
            deferred,
            root_prop.as_ref(),
            root.pre_lp_seed.as_deref(),
        )?;
        if let Some(new_seed) = walk_run.seed {
            root.pre_lp_seed = Some(new_seed);
        }
        root.root_heur_spent = root.root_heur_spent.saturating_add(walk_run.spent);
        if let Some(inc) = walk_run.incumbent {
            opening.adopt_incumbent(inc);
        }
        if let Some(ray) = opening.candidate_ray()
            && rmut.candidate_ray.is_none()
        {
            *rmut.candidate_ray = Some(ray.clone());
        }
    }
    let mut targets = par_targets(rmut, &mut root.primary_lp, root_delta);

    par_root::run_rounds_stage(
        &par_req,
        &mut targets,
        *opening,
        root.pre_lp_seed.as_deref(),
    )
}

/// Checkpoints a stopped portfolio with the basis its LP reached.
fn suspend_par_root(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    mut root: OpenRoot,
    reason: clock::StopReason,
    merged_lb: Option<number::Rational>,
    incumbent: Option<search::IncumbentRecord>,
) -> super::RootStageOutcome {
    *rmut.best_incumbent =
        budgets::merge_best_incumbent_for_ctx(rctx.ctx, rmut.best_incumbent.take(), incumbent);
    if !matches!(
        reason,
        clock::StopReason::WorkLimit | clock::StopReason::Cancelled
    ) {
        rmut.report_dual_bound(rctx, merged_lb.as_ref());
    }
    let partial_basis = root.primary_lp.capture_basis(basis::CaptureWeights::from(
        rctx.mip_policy.search.lex_hold.carry_warm_basis,
    ));
    let point = super::types::RootResumePoint::ParRoot {
        before_lp_fixings: root.before_lp_fixings,
        lowered: Some(root.lowered),
        root_basis: Some(partial_basis),
        root_lb: merged_lb.clone(),
        root_heur_spent: root.root_heur_spent,
        deferred_walk: root.deferred_walk,
    };
    let completion = std::mem::take(rmut.resumed_completion);

    rmut.suspend(reason, merged_lb, None, point, completion)
}

/// Adopts the incumbent and candidate ray of the portfolio, returning the outcome when the ray
/// certifies unboundedness.
fn adopt_portfolio(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    relax: &mut par_root::ParRootContinuation,
) -> Result<Option<super::RootStageOutcome>, search::SearchError> {
    if relax.candidate_ray.is_some() {
        *rmut.candidate_ray = relax.candidate_ray.take();
    }
    let incumbent = relax.incumbent.take();
    if let Some(ref inc) = incumbent {
        budgets::record_verified_incumbent(rmut.verified_incumbents, inc.clone());
    }
    *rmut.best_incumbent =
        budgets::merge_best_incumbent_for_ctx(rctx.ctx, rmut.best_incumbent.take(), incumbent);

    rmut.certify_unbounded(rctx)
}

/// Records this slice's root solve; a cheaper warm re-solve never lowers a carried
/// cold measurement, while fast sifted cold roots preserve an un-starved anchor.
fn record_root_lp_cost(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    primary_lp: &session::LpSession,
) {
    let measured_root_lp = rmut.global_metrics.phase_sub_ticks(metrics::Phase::RootLp);
    let anchor_root_lp = primary_lp.last_solve_anchor_sub_ticks(measured_root_lp);
    rmut.global_metrics
        .merge_lp_cost(lp_cost::LpCostRecord::measured_anchored(
            measured_root_lp,
            anchor_root_lp,
            rctx.ctx.problems.kernel_model.total_nnz(),
        ));
}

/// Builds the root heuristic suite, spends the pre-cut heuristics while no incumbent is known,
/// and hands the relaxation to stage 3 now or in the next slice.
fn enter_cuts(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    mut root: OpenRoot,
    relax: par_root::ParRootContinuation,
    (root_lb, root_node): (Option<number::Rational>, store::StoredNode),
) -> Result<ParRootStageOutcome, search::SearchError> {
    let ctx = rctx.ctx;
    let defer_cuts = rctx.schedule.cut_schedule == super::RootCutSchedule::DeferToNextSlice;
    if !defer_cuts
        && !rctx.has_frac_lazy
        && let Some(out) = rmut.close_gap(
            ctx,
            root_lb.as_ref(),
            relax.reduced_costs.as_ref(),
            &root.before_lp_fixings,
        )
    {
        return Ok(ParRootStageOutcome::EarlyReturn(Box::new(out)));
    }

    let mut suite_driver = heur_init::init_root_heur_suite(
        ctx,
        rctx.mip_policy,
        rmut.heur_scheduler,
        heur_init::RootHeurSeed {
            lowered: &root.lowered,
            root_basis: relax.basis.as_ref(),
            root_point: relax
                .primals
                .clone()
                .or_else(|| relax.steering_primals.clone()),
            best_incumbent: rmut.best_incumbent.as_ref(),
            root_prop: root.root_prop,
        },
    );
    suite_driver.set_pre_lp_seed(root.pre_lp_seed);
    let mut stage3 = Stage3Entry {
        before_lp_fixings: root.before_lp_fixings,
        lowered: root.lowered,
        primary_lp: root.primary_lp,
        root_trail: root.root_trail,
        lp_primals: relax.primals,
        steering_primals: relax.steering_primals,
        root_basis: relax.basis,
        root_lb,
        root_rc_raw: relax.reduced_costs,
        suite_driver,
        root_heur_spent: root.root_heur_spent,
    };

    // Fallback when opening LP paused without a dual bound and parallel rounds later settled one:
    // run deferred `WalkRepair` before pre-cut rounding and root cut loops consume the budget.
    if let Some(deferred) = take_deferred_walk(rctx, rmut, &mut root.deferred_walk)
        && let Some(out) = run_fallback_walk(rctx, rmut, &mut stage3, deferred)?
    {
        return Ok(ParRootStageOutcome::EarlyReturn(Box::new(out)));
    }

    // Fast LP-guided pre-cut check so tight-budget solves get an initial incumbent before
    // root cut loops consume the budget.
    if rctx.mip_policy.heur.enabled.is_on()
        && rmut.best_incumbent.is_none()
        && let Some(prims) = stage3
            .lp_primals
            .as_deref()
            .or(stage3.steering_primals.as_deref())
        && !matches!(
            search::check_budget(rctx.mip_policy, rmut.global_clock, rctx.cancel),
            clock::CheckOutcome::Stop(_)
        )
    {
        let prims = prims.to_vec();
        if let Some(early) = post_lp::run_pre_cut_rounding_pass(rctx, rmut, &mut stage3, prims)? {
            return Ok(ParRootStageOutcome::EarlyReturn(early));
        }
    }

    if defer_cuts {
        return Ok(ParRootStageOutcome::EarlyReturn(Box::new(
            post_lp::build_deferred_cuts_outcome(rctx, rmut, stage3),
        )));
    }

    Ok(ParRootStageOutcome::ContinueToCuts(
        Box::new(stage3),
        Box::new(root_node),
    ))
}

/// Takes the deferred walk when it is still wanted: heuristics are on, no incumbent is known, and
/// both its own slack and the global budget have work left.
fn take_deferred_walk(
    rctx: &super::RootStageCtx<'_>,
    rmut: &super::RootStageMut<'_>,
    deferred_walk: &mut Option<before_lp::DeferredWalkPlan>,
) -> Option<before_lp::DeferredWalkPlan> {
    if rmut.best_incumbent.is_some() || !rctx.mip_policy.heur.enabled.is_on() {
        return None;
    }
    let deferred = deferred_walk.take()?;

    (deferred.remaining_slack_sub_ticks > 0
        && !matches!(
            search::check_budget(rctx.mip_policy, rmut.global_clock, rctx.cancel),
            clock::CheckOutcome::Stop(_)
        ))
    .then_some(deferred)
}

/// Runs the deferred walk from the suite's seed, returning an outcome when its incumbent settles
/// the root.
fn run_fallback_walk(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    stage3: &mut Stage3Entry,
    deferred: before_lp::DeferredWalkPlan,
) -> Result<Option<super::RootStageOutcome>, search::SearchError> {
    let suite_driver = &mut stage3.suite_driver;
    let seed_vec = suite_driver.take_pre_lp_seed();
    let root_prop_opt = suite_driver.root_propagation();
    let walk_run = run_deferred_walk_stage(
        rctx,
        rmut,
        deferred,
        root_prop_opt.as_ref(),
        seed_vec.as_deref(),
    )?;
    suite_driver.set_pre_lp_seed(walk_run.seed.or(seed_vec));
    suite_driver.scheduler = rmut.heur_scheduler.clone();
    stage3.root_heur_spent = stage3.root_heur_spent.saturating_add(walk_run.spent);
    let Some(inc) = walk_run.incumbent else {
        return Ok(None);
    };
    if let Some(crushed) = crate::commit::crush_incumbent_for_pool(rctx.ctx, &inc) {
        suite_driver
            .pool
            .insert(&rctx.ctx.problems.kernel_model, crushed);
    }

    rmut.settle(
        rctx,
        stage3.root_lb.as_ref(),
        stage3.root_rc_raw.as_ref(),
        &stage3.before_lp_fixings,
    )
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
) -> Result<DeferredWalkRun, search::SearchError> {
    let ctx = rctx.ctx;
    let mip_policy = rctx.mip_policy;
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
            outer_cap_sub_ticks: None,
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
        && rmut.accept_incumbent(ctx, inc.clone())
    {
        accepted = Some(inc);
    }
    Ok(DeferredWalkRun {
        spent: walk_spent,
        seed: walk_out.pre_lp_seed,
        incumbent: accepted,
    })
}
