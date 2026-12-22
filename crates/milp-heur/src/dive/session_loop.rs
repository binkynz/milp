//! Core backtracking LP-guided diving loop operating on a [`session::LpSession`].

use std::sync::Arc;

use milp_core::{clock, problem};
use milp_model::kernel::{model, propagation, structure, trail_scope};
use milp_model::lp_bridge::session;
use milp_model::policy;

use super::branch;
use super::tail;
use crate as heur;
use crate::{adapter_budget, dive_hints, verify};

mod backjump;
mod batch;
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
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    let lp = lp_handle.session;
    let frame_start = clock.spent_sub_ticks();
    let arm = req.arm;
    let heur_policy = req.heur_policy;
    let lp_policy = req.lp_policy;
    let cfg = req.cfg;
    let relaxation = req.relaxation;
    let incumbent_f64 = req.incumbent_f64;
    let hints = opts.hints;

    let rule = Some(heur::RuleFamily::Dive(arm));
    let ncols = km.num_cols();

    if opts.active_slot > 0 {
        lp.activate_objective(opts.active_slot)?;
    }
    if lp_handle.ownership == DiveLpOwnership::Owned
        && let Some(basis_state) = req.warm_basis
        && let Err(err) = lp.load_basis_or_adapt(basis_state)
    {
        step::ignore_non_invariant_basis_error(err)?;
    }
    let dive_pivots = u32::try_from(ncols).unwrap_or(u32::MAX).max(512);
    let pivots_cap = lp_policy.max_node_pivots.get().min(dive_pivots);
    let frame_wu = cfg.frame_budget_sub_ticks.map_or_else(
        || clock::DetClock::sub_ticks_to_work_units(lp_policy.node_work_cap.sub_ticks()),
        clock::DetClock::sub_ticks_to_work_units,
    );
    let hint_wu = cfg
        .lp_cost_hint_sub_ticks
        .map_or(0, |h| {
            clock::DetClock::sub_ticks_to_work_units(h.saturating_mul(2))
        })
        .min((frame_wu / 2).max(32_768));
    let step_wu = (frame_wu / 4).max(32_768).max(hint_wu);
    let dive_work_cap =
        policy::DetBudget::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(step_wu))
            .min(lp_policy.node_work_cap);
    let lp_cutoff = incumbent_f64
        .and_then(|inc| branch::cutoff_from_incumbent(km, opts.active_slot, inc, clock));
    let dive_bound_mode = match heur_policy.dive_and_pump.dive_lp_bound_mode {
        policy::BoundEvalMode::Asked => policy::BoundEvalMode::SteeringOnly,
        mode => mode,
    };
    let req_template = session::LpRequest::from_policy(lp_policy)
        .with_bound_mode(dive_bound_mode)
        .with_cutoff(lp_cutoff)
        .with_budget(
            policy::PositiveCount::new(pivots_cap, "dive_pivots")
                .unwrap_or(lp_policy.max_node_pivots),
            dive_work_cap,
        );

    let obj_coeffs = verify::objective_coeffs_f64_at(km, opts.active_slot);
    let obj_i64 = verify::objective_coeffs_i64_at(km, opts.active_slot);
    // Two dense objective vectors, each an `ncols` fill plus one scatter per level term.
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, opts.active_slot).saturating_mul(2),
    );
    let level_id = km
        .levels()
        .get(opts.active_slot)
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let (mut prop, mut cur_trail) = if let Some(pair) =
        verify::completion_stage::setup::try_clone_root_propagation(
            opts.root_prop,
            km,
            opts.local_boxes,
            opts.active_slot,
            clock,
        ) {
        pair
    } else {
        if !verify::completion_stage::setup::setup_fits_frame(
            clock,
            verify::completion_stage::setup::propagation_setup_ops(
                km,
                opts.shared_model,
                opts.local_boxes,
            ),
        ) {
            return Ok(verify::completion_stage::RuleOutcome::None);
        }
        let km_arc =
            verify::completion_stage::setup::shared_or_cloned_model(km, opts.shared_model, clock);
        let mut fresh_prop = propagation::Propagation::new(Arc::clone(&km_arc));
        clock.record(clock::CounterFamily::Scan, fresh_prop.setup_ops());
        let Some(mut fresh_trail) =
            verify::completion_stage::setup::trail_from_model_and_boxes(km, opts.local_boxes)?
        else {
            return Ok(verify::completion_stage::RuleOutcome::None);
        };
        clock.record(
            clock::CounterFamily::Scan,
            verify::trail_setup_ops(km, opts.local_boxes),
        );

        if relaxation.is_none() || opts.local_boxes.is_some() {
            let init_prop_cap =
                verify::completion_stage::setup::initial_propagation_cap_sub_ticks(clock, km);
            let mut pframe = clock.push_frame_sub_ticks(init_prop_cap.max(1));
            let init_out =
                fresh_prop.propagate(&mut fresh_trail, st, level_id, None, pframe.clock_mut());
            let _ = pframe.finish();
            match init_out {
                propagation::PropagateOutcome::Consistent { .. } => {}
                propagation::PropagateOutcome::BudgetExpired { .. } => {
                    if !verify::completion_stage::setup::setup_fits_frame(
                        clock,
                        verify::completion_stage::setup::propagation_setup_ops(
                            km,
                            Some(&km_arc),
                            opts.local_boxes,
                        ),
                    ) {
                        return Ok(verify::completion_stage::RuleOutcome::None);
                    }
                    let Some(fresh) = verify::completion_stage::setup::trail_from_model_and_boxes(
                        km,
                        opts.local_boxes,
                    )?
                    else {
                        return Ok(verify::completion_stage::RuleOutcome::None);
                    };
                    clock.record(
                        clock::CounterFamily::Scan,
                        verify::trail_setup_ops(km, opts.local_boxes),
                    );
                    fresh_trail = fresh;
                    fresh_prop = propagation::Propagation::new(Arc::clone(&km_arc));
                    clock.record(clock::CounterFamily::Scan, fresh_prop.setup_ops());
                }
                propagation::PropagateOutcome::Conflict { .. } => {
                    return Ok(verify::completion_stage::RuleOutcome::None);
                }
                propagation::PropagateOutcome::Invariant(err) => {
                    return Err(err.into());
                }
            }
        }
        (fresh_prop, fresh_trail)
    };

    let mut synced_lp_len = 0_usize;
    if !branch::sync_dive_trail_into_lp(&cur_trail, &mut synced_lp_len, lp, clock)? {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    let (mut cur_primal, mut cur_obj) = if let Some(rel) = relaxation {
        let primal: Vec<f64> = km
            .columns()
            .iter()
            .map(|spec| rel.value(spec.id).unwrap_or(0.0))
            .collect();
        let obj = branch::obj_dot(&obj_coeffs, &primal);
        // One relaxation lookup per column plus one objective product per column.
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(ncols.saturating_mul(2)).unwrap_or(u64::MAX),
        );
        (primal, obj)
    } else {
        match lp.solve(req_template, cancel, clock)? {
            session::LpOutcome::Optimal {
                objective_approx,
                primal,
                ..
            } => {
                let obj = if objective_approx.is_finite() {
                    objective_approx
                } else {
                    clock.record(
                        clock::CounterFamily::Scan,
                        u64::try_from(obj_coeffs.len().div_ceil(8).max(1)).unwrap_or(1),
                    );
                    branch::obj_dot(&obj_coeffs, &primal)
                };
                if !obj.is_finite() || lp_cutoff.is_some_and(|cut| obj > (cut as f64) + 1e-6) {
                    return Ok(verify::completion_stage::RuleOutcome::None);
                }
                (primal, obj)
            }
            _ => return Ok(verify::completion_stage::RuleOutcome::None),
        }
    };

    let initial_primal = cur_primal.clone();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(initial_primal.len()).unwrap_or(u64::MAX),
    );
    let (mut up_pseudocosts, mut down_pseudocosts) =
        dive_hints::seed_dive_pseudocosts(km, hints.pseudocosts, clock);
    let has_seeded_pseudocosts = hints.pseudocosts.is_some();
    let policy_depth = super::planning_depth(heur_policy);
    let explicit_max_depth = heur_policy
        .dive_and_pump
        .dive_max_depth
        .map(policy::PositiveCount::as_usize);
    let mut batch_cap = ncols.max(1);
    let mixed_split = (!opts.defer_completion)
        .then(|| {
            adapter_budget::split_mixed_integer_frame_budget_with_hint(
                km,
                lp_policy,
                cfg.frame_budget_sub_ticks,
                cfg.lp_cost_hint_sub_ticks,
            )
        })
        .flatten();
    let search_rem = mixed_split.map(|(search_cap, _)| {
        search_cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start))
    });
    let search_budget_cap = search_rem.unwrap_or_else(|| {
        cfg.frame_budget_sub_ticks.map_or_else(
            || lp_policy.node_work_cap.sub_ticks(),
            |total| total.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start)),
        )
    });
    let mut step_cost =
        batch::StepCost::from_prior(cfg.lp_cost_hint_sub_ticks.unwrap_or_else(|| {
            (dive_work_cap.sub_ticks() / 8).max(clock::DetClock::work_units_to_sub_ticks(4_096))
        }));
    let mut early_outcome: Option<verify::completion_stage::RuleOutcome> = None;
    let target = verify::completion_stage::CompletionTarget::new(
        heur::CandidateSource::Diving,
        rule,
        opts.defer_completion,
        opts.active_slot,
    );

    if search_rem != Some(0) {
        let search_start = clock.spent_sub_ticks();
        let backtrack_work_cap = if incumbent_f64.is_none() {
            search_budget_cap / 2
        } else {
            search_budget_cap / 4
        };
        let mut backtrack_work_used = 0_u64;
        let mut search_frame = clock.push_frame_sub_ticks(search_rem.unwrap_or(u64::MAX / 4));
        let s_clk = search_frame.clock_mut();
        let mut open_cols = branch::open_integer_columns(km, &cur_trail, s_clk);
        let mut path = backjump::StepStack::default();
        let mut last_conflict: Option<usize> = None;
        let mut forced: Option<branch::BranchChoice> = None;

        for depth in 0_usize.. {
            if let Some(limit) = explicit_max_depth
                && depth >= limit
            {
                break;
            }
            if s_clk.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }

            let ray_ref = hints
                .root_point
                .or_else(|| (depth > 0).then_some(initial_primal.as_slice()));
            let score_ctx = branch::BranchScoreInput {
                km,
                st,
                arm,
                cur_trail: &cur_trail,
                primal: &cur_primal,
                root_point: ray_ref,
                incumbent: incumbent_f64,
                obj_coeffs: &obj_coeffs,
                up_pc: &up_pseudocosts,
                down_pc: &down_pseudocosts,
                has_seeded_pseudocosts,
            };
            let mut choices = branch::collect_branch_candidates(&score_ctx, &mut open_cols, s_clk);
            if choices.is_empty() {
                break;
            }

            let frac_count = choices.len();
            path.observe(frac_count);
            let rem_search_sub = search_budget_cap
                .saturating_sub(s_clk.spent_sub_ticks().saturating_sub(search_start));
            let prior_steps = super::MIN_USEFUL_LP_STEPS.min(policy_depth.max(1));
            let step_limit = if incumbent_f64.is_none() { 16 } else { 32 };
            let target_steps = step_cost
                .affordable_steps(rem_search_sub, prior_steps)
                .min(step_limit)
                .min(policy_depth.max(1));
            // The steps left share the open fractional columns, so the last one reaches a leaf.
            let mut cur_batch = frac_count
                .div_ceil(target_steps)
                .clamp(1, batch_cap.min(frac_count).max(1));
            branch::order_top_choices(&mut choices, cur_batch);
            if let Some(flip) = forced.take() {
                choices = vec![flip];
                cur_batch = 1;
            } else if let Some(at) =
                last_conflict.and_then(|col| choices.iter().position(|c| c.col == col))
                && let Some(prefix) = choices.get_mut(..=at)
            {
                prefix.rotate_right(1);
            }

            let mut step_ok = false;
            loop {
                if s_clk.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                    break;
                }

                let step_env = step::DiveLpStepEnv {
                    km,
                    st,
                    level_id,
                    req_template,
                    obj_coeffs: &obj_coeffs,
                    obj_i64: &obj_i64,
                    lp_policy,
                    target,
                    lp_cost_hint_sub_ticks: cfg.lp_cost_hint_sub_ticks,
                    lp_cutoff,
                    cancel,
                };
                let lp_mark = lp.mark();
                let prev_synced = synced_lp_len;
                let mut scope = trail_scope::PropagationScope::new(&mut cur_trail, &mut prop);
                let (trail_mark, prop_mark) = (scope.mark(), scope.prop_mark());
                let mut decisions = Vec::new();
                let step_t0 = s_clk.spent_sub_ticks();
                let rem = search_budget_cap.saturating_sub(step_t0.saturating_sub(search_start));
                let batch_ctx = batch::BatchCtx {
                    km,
                    st,
                    level_id,
                    primal: &cur_primal,
                    prop_cap: rem / 8,
                };
                let trial_res = (|| -> Result<step::DiveStepOutcome, heur::HeurError> {
                    let picked = choices.get(..cur_batch).unwrap_or(&choices);
                    let Some(fixed) = batch::fix_batch(&batch_ctx, picked, &mut scope, s_clk)?
                    else {
                        return Ok(step::DiveStepOutcome::Reject);
                    };
                    decisions = fixed;
                    let (tr_ref, prop_ref) = scope.parts();
                    let mut step_ctx = step::DiveLpStepCtx {
                        env: &step_env,
                        cur_obj,
                        cur_primal: &cur_primal,
                        lp,
                        synced_lp_len: &mut synced_lp_len,
                    };
                    step::eval_dive_lp_step(&mut step_ctx, tr_ref, prop_ref, s_clk)
                })();

                match step::finish_dive_lp_step(lp, lp_mark, scope, s_clk, trial_res)? {
                    step::DiveStepOutcome::Accept(next_obj, primal) => {
                        let delta_obj = (next_obj - cur_obj).max(0.0);
                        let per_var_gain = delta_obj / (decisions.len().max(1) as f64);
                        for decision in &decisions {
                            branch::update_dive_pseudocost(
                                decision.col,
                                decision.side,
                                decision.value,
                                decision.prev_x,
                                per_var_gain,
                                &mut up_pseudocosts,
                                &mut down_pseudocosts,
                            );
                        }
                        let retry = match (cur_batch, choices.first()) {
                            (2.., _) => backjump::Retry::Smaller(cur_batch / 2),
                            (_, Some(lead)) if !lead.is_settled_by(&decisions) => {
                                backjump::Retry::Flip(lead.flipped())
                            }
                            _ => backjump::Retry::Exhausted,
                        };
                        path.push(backjump::StepRecord {
                            lp_mark,
                            trail_mark,
                            prop_mark,
                            synced_lp_len: prev_synced,
                            primal: std::mem::replace(&mut cur_primal, primal),
                            obj: std::mem::replace(&mut cur_obj, next_obj),
                            begun_sub_ticks: step_t0,
                            retry,
                        });
                        last_conflict = None;
                        step_cost.record(s_clk.spent_sub_ticks().saturating_sub(step_t0));
                        if cur_batch == batch_cap {
                            batch_cap = batch_cap.saturating_mul(2).min(ncols.max(1));
                        }
                        step_ok = true;
                        break;
                    }
                    step::DiveStepOutcome::Early(found) => {
                        early_outcome = Some(found);
                    }
                    step::DiveStepOutcome::Reject => {}
                }
                synced_lp_len = prev_synced.min(cur_trail.entries().len());
                if early_outcome.is_some() {
                    break;
                }

                if cur_batch > 1 {
                    cur_batch = (cur_batch / 2).max(1);
                    batch_cap = batch_cap.min(cur_batch);
                    continue;
                }

                // Single-variable primary branch failed: spend a backtrack on alternate value if budget allows.
                if backtrack_work_used >= backtrack_work_cap || s_clk.is_frame_expired() {
                    break;
                }
                let Some(top) = choices.first().copied() else {
                    break;
                };
                // A decision that propagation flipped, or a forced flip, has no side left.
                if top.is_settled_by(&decisions) {
                    break;
                }
                let alternate = top.flipped();

                let bt_start_sub = s_clk.spent_sub_ticks();
                let alt_lp_mark = lp.mark();
                let alt_prev_synced = synced_lp_len;
                let prev_x = cur_primal.get(top.col).copied().unwrap_or(0.0);
                let mut alt_scope = trail_scope::PropagationScope::new(&mut cur_trail, &mut prop);
                let (trail_mark, prop_mark) = (alt_scope.mark(), alt_scope.prop_mark());
                let alt_trial_res = (|| -> Result<step::DiveStepOutcome, heur::HeurError> {
                    if batch::fix_batch(&batch_ctx, &[alternate], &mut alt_scope, s_clk)?.is_none()
                    {
                        return Ok(step::DiveStepOutcome::Reject);
                    }
                    let (tr_ref, prop_ref) = alt_scope.parts();
                    let mut step_ctx = step::DiveLpStepCtx {
                        env: &step_env,
                        cur_obj,
                        cur_primal: &cur_primal,
                        lp,
                        synced_lp_len: &mut synced_lp_len,
                    };
                    step::eval_dive_lp_step(&mut step_ctx, tr_ref, prop_ref, s_clk)
                })();

                match step::finish_dive_lp_step(lp, alt_lp_mark, alt_scope, s_clk, alt_trial_res)? {
                    step::DiveStepOutcome::Accept(next_obj, primal) => {
                        let delta_obj = (next_obj - cur_obj).max(0.0);
                        branch::update_dive_pseudocost(
                            top.col,
                            top.alt_side,
                            top.alt_val,
                            prev_x,
                            delta_obj,
                            &mut up_pseudocosts,
                            &mut down_pseudocosts,
                        );
                        path.push(backjump::StepRecord {
                            lp_mark: alt_lp_mark,
                            trail_mark,
                            prop_mark,
                            synced_lp_len: alt_prev_synced,
                            primal: std::mem::replace(&mut cur_primal, primal),
                            obj: std::mem::replace(&mut cur_obj, next_obj),
                            begun_sub_ticks: bt_start_sub,
                            retry: backjump::Retry::Exhausted,
                        });
                        last_conflict = None;
                        step_ok = true;
                        break;
                    }
                    step::DiveStepOutcome::Early(found) => {
                        early_outcome = Some(found);
                    }
                    step::DiveStepOutcome::Reject => {}
                }
                synced_lp_len = alt_prev_synced.min(cur_trail.entries().len());
                backtrack_work_used = backtrack_work_used
                    .saturating_add(s_clk.spent_sub_ticks().saturating_sub(bt_start_sub));
                break;
            }

            if step_ok {
                continue;
            }
            if early_outcome.is_some()
                || backtrack_work_used >= backtrack_work_cap
                || s_clk.is_frame_expired()
            {
                break;
            }
            last_conflict = choices.first().map(|c| c.col).or(last_conflict);
            let state = backjump::DiveState {
                lp: &mut *lp,
                trail: &mut cur_trail,
                prop: &mut prop,
                synced_lp_len: &mut synced_lp_len,
            };
            let Some(landed) = path.backjump(state, s_clk)? else {
                break;
            };
            // Work below the abandoned step is spent backtracking budget.
            backtrack_work_used = backtrack_work_used.saturating_add(
                s_clk
                    .spent_sub_ticks()
                    .saturating_sub(landed.begun_sub_ticks),
            );
            cur_primal = landed.primal;
            cur_obj = landed.obj;
            open_cols = branch::open_integer_columns(km, &cur_trail, s_clk);
            match landed.retry {
                backjump::Retry::Smaller(cap) => batch_cap = cap.max(1),
                backjump::Retry::Flip(choice) => forced = Some(choice),
                backjump::Retry::Exhausted => {}
            }
        }

        let _ = search_frame.finish();
    }

    if let Some(found) = early_outcome {
        return Ok(found);
    }

    let mut outcome = verify::completion_stage::RuleOutcome::None;
    if (!clock.is_frame_expired() || opts.defer_completion)
        && !clock::CancelToken::any_cancelled(cancel)
        && lp_cutoff.is_none_or(|cut| cur_obj <= (cut as f64) + 1e-6)
    {
        let sweep_cap = mixed_split.and_then(|(_, reserve)| {
            cfg.frame_budget_sub_ticks.map(|total| {
                let rem = total.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start));
                if opts.defer_completion {
                    rem
                } else {
                    rem.saturating_sub(reserve)
                }
            })
        });
        let mut tail_ctx = tail::TailCompleteInput {
            km,
            st,
            level_id,
            cur_trail: &cur_trail,
            prop: &mut prop,
            primal: &cur_primal,
            obj_i64: &obj_i64,
            lp_policy,
            target,
            sweep_cap,
            cancel,
        };
        outcome = tail::tail_complete(&mut tail_ctx, clock)?;
    }

    Ok(outcome)
}
