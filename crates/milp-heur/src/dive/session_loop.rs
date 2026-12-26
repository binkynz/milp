//! Core backtracking LP-guided diving loop operating on a [`session::LpSession`].

use milp_core::clock;
use milp_model::kernel::{model, structure};
use milp_model::lp_bridge::session;
use milp_model::policy;

use super::branch;
use super::tail;
use crate as heur;
use crate::verify::completion_stage::{self, setup};
use crate::{adapter_budget, dive_hints, verify};

mod backjump;
mod batch;
mod search;
mod step;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DiveLpOwnership {
    Live,
    Owned,
}

pub(super) struct DiveLpHandle<'a> {
    pub(super) session: &'a mut session::LpSession,
    pub(super) ownership: DiveLpOwnership,
}

pub(super) fn run_dive_with_session(
    km: &model::Model,
    st: &structure::Structure,
    req: super::DiveRequest<'_>,
    opts: super::DiveSuiteOpts<'_>,
    lp_handle: DiveLpHandle<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<completion_stage::RuleOutcome, heur::HeurError> {
    let frame_start = clock.spent_sub_ticks();
    let lp = prepare_session(lp_handle, &req, opts.active_slot)?;
    let lp_cutoff = req
        .incumbent_f64
        .and_then(|inc| branch::cutoff_from_incumbent(km, opts.active_slot, inc, clock));
    let work_cap = step_work_cap(&req);
    let obj_coeffs = verify::objective_coeffs_f64_at(km, opts.active_slot);
    let obj_i64 = verify::objective_coeffs_i64_at(km, opts.active_slot);
    // Two dense objective vectors, each an `ncols` fill plus one scatter per level term.
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, opts.active_slot).saturating_mul(2),
    );
    let env = step::DiveLpStepEnv {
        km,
        st,
        level_id: setup::objective_level_id(km, opts.active_slot),
        req_template: step_request(km, &req, work_cap, lp_cutoff),
        obj_coeffs: &obj_coeffs,
        obj_i64: &obj_i64,
        lp_policy: req.lp_policy,
        target: completion_stage::CompletionTarget::new(
            heur::CandidateSource::Diving,
            Some(heur::RuleFamily::Dive(req.arm)),
            opts.defer_completion,
            opts.active_slot,
        ),
        lp_cost_hint_sub_ticks: req.cfg.lp_cost_hint_sub_ticks,
        lp_cutoff,
        cancel,
    };
    let Some(mut node) = starting_node(&env, &req, &opts, lp, clock)? else {
        return Ok(completion_stage::RuleOutcome::None);
    };

    let initial_primal = node.primal.clone();
    clock.record_scan(initial_primal.len());
    let pseudocosts = dive_hints::seed_dive_pseudocosts(km, opts.hints.pseudocosts, clock);
    let budget = frame_budget(km, &req, &opts, frame_start);
    let search_left = budget.search_left(clock);
    if search_left != Some(0) {
        let budget_sub_ticks = search_left
            .or_else(|| budget.total_left(clock))
            .unwrap_or_else(|| req.lp_policy.node_work_cap.sub_ticks());
        let plan = search::SearchPlan::new(&req, &opts, &initial_primal, budget_sub_ticks);
        let step_cost = batch::StepCost::from_prior(step_cost_prior(&req, work_cap));
        let mut frame = clock.push_frame_sub_ticks(search_left.unwrap_or(u64::MAX / 4));
        let found = search::DiveSearch::new(&env, plan, pseudocosts, step_cost)
            .run(&mut node, frame.clock_mut())?;
        let _ = frame.finish();
        if let Some(found) = found {
            return Ok(found);
        }
    }

    complete_tail(&env, &mut node, &budget, clock)
}

/// Points the session at the dived objective and, when the dive owns it, at the warm basis.
fn prepare_session<'a>(
    handle: DiveLpHandle<'a>,
    req: &super::DiveRequest<'_>,
    active_slot: usize,
) -> Result<&'a mut session::LpSession, heur::HeurError> {
    let lp = handle.session;
    if active_slot > 0 {
        lp.activate_objective(active_slot)?;
    }
    if handle.ownership == DiveLpOwnership::Owned
        && let Some(basis_state) = req.warm_basis
        && let Err(err) = lp.load_basis_or_adapt(basis_state)
    {
        step::ignore_non_invariant_basis_error(err)?;
    }

    Ok(lp)
}

/// Work cap of one dive LP: a quarter of the frame, or twice the known LP cost when that is more.
fn step_work_cap(req: &super::DiveRequest<'_>) -> policy::DetBudget {
    let node_cap = req.lp_policy.node_work_cap;
    let frame_wu = clock::DetClock::sub_ticks_to_work_units(
        req.cfg
            .frame_budget_sub_ticks
            .unwrap_or_else(|| node_cap.sub_ticks()),
    );
    let hint_wu = req
        .cfg
        .lp_cost_hint_sub_ticks
        .map_or(0, |hint| {
            clock::DetClock::sub_ticks_to_work_units(hint.saturating_mul(2))
        })
        .min((frame_wu / 2).max(32_768));
    let step_wu = (frame_wu / 4).max(32_768).max(hint_wu);

    policy::DetBudget::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(step_wu))
        .min(node_cap)
}

/// The request every LP of the dive solves with.
fn step_request(
    km: &model::Model,
    req: &super::DiveRequest<'_>,
    work_cap: policy::DetBudget,
    lp_cutoff: Option<i64>,
) -> session::LpRequest {
    let max_pivots = req.lp_policy.max_node_pivots;
    let dive_pivots = u32::try_from(km.num_cols()).unwrap_or(u32::MAX).max(512);
    let pivots_cap = max_pivots.get().min(dive_pivots);
    let bound_mode = match req.heur_policy.dive_and_pump.dive_lp_bound_mode {
        policy::BoundEvalMode::Asked => policy::BoundEvalMode::SteeringOnly,
        mode => mode,
    };

    session::LpRequest::from_policy(req.lp_policy)
        .with_bound_mode(bound_mode)
        .with_cutoff(lp_cutoff)
        .with_budget(
            policy::PositiveCount::new(pivots_cap, "dive_pivots").unwrap_or(max_pivots),
            work_cap,
        )
}

/// Propagates the starting boxes, loads them into the LP, and finds the point the dive starts
/// from. Returns `None` when there is nothing to dive from.
fn starting_node<'a>(
    env: &step::DiveLpStepEnv<'_>,
    req: &super::DiveRequest<'_>,
    opts: &super::DiveSuiteOpts<'_>,
    lp: &'a mut session::LpSession,
    clock: &mut clock::DetClock,
) -> Result<Option<step::DiveNode<'a>>, heur::HeurError> {
    // A dive from the root relaxation starts on the model's own boxes.
    let first_run = if req.relaxation.is_none() || opts.local_boxes.is_some() {
        setup::FirstRun::Capped(setup::initial_propagation_cap_sub_ticks(clock, env.km))
    } else {
        setup::FirstRun::Skip
    };
    let base_req = setup::BaseRequest {
        km: env.km,
        st: env.st,
        shared_model: opts.shared_model,
        root_prop: opts.root_prop,
        local_boxes: opts.local_boxes,
        active_slot: opts.active_slot,
        built_trail: None,
        first_run,
    };
    let setup::BaseState::Ready(base) = setup::base_propagation(base_req, clock)? else {
        return Ok(None);
    };

    let mut synced_lp_len = 0_usize;
    if !branch::sync_dive_trail_into_lp(&base.trail, &mut synced_lp_len, lp, clock)? {
        return Ok(None);
    }
    let Some((primal, obj)) = starting_point(env, req, lp, clock)? else {
        return Ok(None);
    };

    Ok(Some(step::DiveNode {
        lp,
        trail: base.trail,
        prop: base.prop,
        synced_lp_len,
        primal,
        obj,
    }))
}

/// The given relaxation, or else the LP optimum over the starting boxes, with its objective.
/// Returns `None` when the LP has no optimum within the cutoff.
fn starting_point(
    env: &step::DiveLpStepEnv<'_>,
    req: &super::DiveRequest<'_>,
    lp: &mut session::LpSession,
    clock: &mut clock::DetClock,
) -> Result<Option<(Vec<f64>, f64)>, heur::HeurError> {
    if let Some(rel) = req.relaxation {
        let primal: Vec<f64> = env
            .km
            .columns()
            .iter()
            .map(|spec| rel.value(spec.id).unwrap_or(0.0))
            .collect();
        let obj = branch::obj_dot(env.obj_coeffs, &primal);
        // One relaxation lookup per column plus one objective product per column.
        clock.record_scan(env.km.num_cols().saturating_mul(2));
        return Ok(Some((primal, obj)));
    }

    let session::LpOutcome::Optimal {
        objective_approx,
        primal,
        ..
    } = lp.solve(env.req_template, env.cancel, clock)?
    else {
        return Ok(None);
    };
    let obj = env.objective_of(objective_approx, &primal, clock);

    Ok((obj.is_finite() && env.meets_cutoff(obj)).then_some((primal, obj)))
}

fn frame_budget(
    km: &model::Model,
    req: &super::DiveRequest<'_>,
    opts: &super::DiveSuiteOpts<'_>,
    start_sub_ticks: u64,
) -> adapter_budget::FrameBudget {
    let total_sub_ticks = req.cfg.frame_budget_sub_ticks;
    let split = if opts.defer_completion {
        None
    } else {
        adapter_budget::split_mixed_integer_frame_budget_with_hint(
            km,
            req.lp_policy,
            total_sub_ticks,
            req.cfg.lp_cost_hint_sub_ticks,
        )
    };

    adapter_budget::FrameBudget {
        start_sub_ticks,
        total_sub_ticks,
        split,
    }
}

/// Assumed work of a dive step before the first one is measured.
fn step_cost_prior(req: &super::DiveRequest<'_>, work_cap: policy::DetBudget) -> u64 {
    req.cfg.lp_cost_hint_sub_ticks.unwrap_or_else(|| {
        (work_cap.sub_ticks() / 8).max(clock::DetClock::work_units_to_sub_ticks(4_096))
    })
}

/// Rounds and completes the point the search ended on, if there is work left and it can improve.
fn complete_tail(
    env: &step::DiveLpStepEnv<'_>,
    node: &mut step::DiveNode<'_>,
    budget: &adapter_budget::FrameBudget,
    clock: &mut clock::DetClock,
) -> Result<completion_stage::RuleOutcome, heur::HeurError> {
    if (clock.is_frame_expired() && !env.target.defer_completion)
        || clock::CancelToken::any_cancelled(env.cancel)
        || !env.meets_cutoff(node.obj)
    {
        return Ok(completion_stage::RuleOutcome::None);
    }
    let sweep_cap = budget.split.and_then(|(_, reserve)| {
        budget
            .total_left(clock)
            .map(|left| left.saturating_sub(reserve))
    });

    tail::tail_complete(
        &mut env.tail_input(&node.trail, &mut node.prop, &node.primal, sweep_cap),
        clock,
    )
}
