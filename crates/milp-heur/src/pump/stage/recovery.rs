//! Interval repair, mid-pump escape, and fallback sweep recovery helpers for [`super::run_pump_stage`].

use milp_core::clock;
use milp_model::policy;

use super::super::repair;
use crate as heur;
use crate::{interval_sweep, row_eval, verify, walk_sat};

pub(super) enum IntervalRepairOutcome {
    Continue,
    BreakStage,
    ReturnCandidate(heur::PrimalCandidate),
}

pub(super) struct IntervalRepairState<'a> {
    pub(super) target: &'a [i64],
    pub(super) round_near: &'a mut Option<(usize, Vec<i64>)>,
    pub(super) best_stage_target: &'a mut Option<(usize, Vec<i64>)>,
    pub(super) repair_cooldown_sub: &'a mut u64,
    pub(super) last_repair_sub: &'a mut u64,
    pub(super) need_perturb: &'a mut bool,
    pub(super) alpha_ppm: u32,
}

pub(super) struct MidPumpEscapeInput<'a> {
    pub(super) target: &'a [i64],
    pub(super) round_near: Option<(usize, Vec<i64>)>,
    pub(super) best_stage_target: &'a Option<(usize, Vec<i64>)>,
    pub(super) rem_mid_repair: u64,
}

pub(super) fn try_interval_repair_step(
    ctx: &super::PumpStageCtx<'_>,
    budget: &super::PumpStageBudget,
    state: &mut super::PumpStageMut<'_>,
    repair_state: &mut IntervalRepairState<'_>,
    clock: &mut clock::DetClock,
) -> Result<IntervalRepairOutcome, heur::HeurError> {
    let km = ctx.verify_ctx.km;
    let mut repaired = repair_state.target.to_vec();
    let r_rem = budget.mixed_split.map(|(search_cap, _)| {
        search_cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(budget.frame_start))
    });
    let mut repaired_sat = false;
    if r_rem != Some(0) && !clock.is_frame_expired() {
        let sweep_t0 = clock.spent_sub_ticks();
        let sweep_est =
            clock::DetClock::work_units_to_sub_ticks(budget.nnz.saturating_mul(2).max(1_024));
        let fixed_sweep_cap = (budget.frame_total_budget / 8)
            .max(sweep_est.min(budget.frame_total_budget / 4))
            .max(1);
        let sweep_cap = r_rem
            .map_or(fixed_sweep_cap, |sr| fixed_sweep_cap.min(sr))
            .max(1);
        let mut rframe = clock.push_frame_sub_ticks(sweep_cap);
        if let Some(mut inc) =
            row_eval::IncrementalRows::from_model_widened_continuous(km, &repaired, &mut rframe)
        {
            let _ = interval_sweep::sweep_in_place(
                km,
                state.trial_trail.boxes(),
                &mut repaired,
                &mut inc,
                ctx.obj_i64,
                1,
                &mut rframe,
            );
            if !inc.is_all_satisfied() {
                repair::quick_violated_local_repair(
                    km,
                    state.trial_trail.boxes(),
                    &mut repaired,
                    &mut inc,
                    ctx.obj_i64,
                    &mut rframe,
                );
            }
            repaired_sat = inc.is_all_satisfied();
            let viol = inc.total_violated();
            state.comp_state.record_near(viol, &repaired);
            if viol > 0 {
                *repair_state.round_near = Some((viol, repaired.clone()));
            }
            if repair_state
                .best_stage_target
                .as_ref()
                .is_none_or(|(bv, _)| viol < *bv)
            {
                *repair_state.best_stage_target = Some((viol, repaired.clone()));
            }
        }
        let _ = rframe.finish();
        let sweep_spent = clock.spent_sub_ticks().saturating_sub(sweep_t0);
        *repair_state.repair_cooldown_sub = sweep_spent.saturating_mul(4).max(1);
        *repair_state.last_repair_sub = clock.spent_sub_ticks();
        if clock.is_frame_expired() {
            return Ok(IntervalRepairOutcome::BreakStage);
        }
    }
    if !clock.is_frame_expired() && (repaired_sat || ctx.has_continuous) {
        match repair::try_complete_pump_point(ctx.verify_ctx, &repaired, state.comp_state, clock)? {
            repair::PumpCompletionOutcome::Candidate(cand) => {
                if !ctx.opts.defer_completion && ctx.has_continuous {
                    return Ok(IntervalRepairOutcome::ReturnCandidate(cand));
                }
                let better = state
                    .best_cand
                    .as_ref()
                    .is_none_or(|prev| cand.objective < prev.objective);
                if better {
                    *state.best_cand = Some(cand);
                }
                if repair_state.alpha_ppm == 0 {
                    return Ok(IntervalRepairOutcome::BreakStage);
                }
            }
            repair::PumpCompletionOutcome::PendingSkeletons(list) => {
                for skel in list {
                    verify::completion_stage::skeleton::push_unique_skeleton(
                        state.skeletons,
                        skel,
                        clock,
                    );
                }
                if repair_state.alpha_ppm == 0 {
                    return Ok(IntervalRepairOutcome::BreakStage);
                }
            }
            repair::PumpCompletionOutcome::InfeasibleOrSkipped => {
                if !ctx.opts.defer_completion && ctx.has_continuous {
                    *repair_state.need_perturb = true;
                }
            }
            repair::PumpCompletionOutcome::NotTried => {}
        }
    }
    Ok(IntervalRepairOutcome::Continue)
}

pub(super) fn run_fallback_sweep(
    ctx: &super::PumpStageCtx<'_>,
    budget: &super::PumpStageBudget,
    state: &mut super::PumpStageMut<'_>,
    mut fallback: Vec<i64>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let km = ctx.verify_ctx.km;
    let sweep_rem = budget.mixed_split.and_then(|(_, reserve)| {
        ctx.cfg.frame_budget_sub_ticks.map(|total| {
            total
                .saturating_sub(clock.spent_sub_ticks().saturating_sub(budget.frame_start))
                .saturating_sub(reserve)
        })
    });
    let mut fallback_sat = false;
    if sweep_rem != Some(0) {
        let mut fframe = clock.push_frame_sub_ticks(sweep_rem.unwrap_or(u64::MAX / 4));
        if let Some(mut inc) =
            row_eval::IncrementalRows::from_model_widened_continuous(km, &fallback, &mut fframe)
        {
            let _ = interval_sweep::sweep_in_place(
                km,
                state.trial_trail.boxes(),
                &mut fallback,
                &mut inc,
                ctx.obj_i64,
                3,
                &mut fframe,
            );
            if !inc.is_all_satisfied() {
                repair::quick_violated_local_repair(
                    km,
                    state.trial_trail.boxes(),
                    &mut fallback,
                    &mut inc,
                    ctx.obj_i64,
                    &mut fframe,
                );
            }
            fallback_sat = inc.is_all_satisfied();
            state
                .comp_state
                .record_near(inc.total_violated(), &fallback);
        }
        let _ = fframe.finish();
    }
    if !clock.is_frame_expired() && (fallback_sat || ctx.has_continuous) {
        match repair::try_complete_pump_point(ctx.verify_ctx, &fallback, state.comp_state, clock)? {
            repair::PumpCompletionOutcome::Candidate(cand) => {
                if !ctx.opts.defer_completion && ctx.has_continuous {
                    return Ok(Some(cand));
                }
                *state.best_cand = Some(cand);
            }
            repair::PumpCompletionOutcome::PendingSkeletons(list) => {
                for skel in list {
                    verify::completion_stage::skeleton::push_unique_skeleton(
                        state.skeletons,
                        skel,
                        clock,
                    );
                }
            }
            repair::PumpCompletionOutcome::InfeasibleOrSkipped
            | repair::PumpCompletionOutcome::NotTried => {}
        }
    }
    Ok(None)
}

pub(super) fn try_mid_pump_escape(
    ctx: &super::PumpStageCtx<'_>,
    budget: &super::PumpStageBudget,
    lp_policy: &policy::LpBridgePolicy,
    input: MidPumpEscapeInput<'_>,
    mid_repair_spent_sub: &mut u64,
    skeletons: &mut Vec<verify::PendingSkeleton>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let MidPumpEscapeInput {
        target,
        round_near,
        best_stage_target,
        rem_mid_repair,
    } = input;
    let km = ctx.verify_ctx.km;
    let cancel = ctx.verify_ctx.cancel;
    let mut mid_seed = round_near.or_else(|| {
        best_stage_target
            .as_ref()
            .filter(|(bv, _)| *bv > 0)
            .cloned()
    });
    if mid_seed.is_none() && !clock.is_frame_expired() {
        let eval_cap = (budget.frame_total_budget / 16).max(1);
        let mut eframe = clock.push_frame_sub_ticks(eval_cap);
        if let Some(inc) =
            row_eval::IncrementalRows::from_model_widened_continuous(km, target, &mut eframe)
        {
            let v = inc.total_violated();
            if v > 0 {
                mid_seed = Some((v, target.to_vec()));
            }
        }
        let _ = eframe.finish();
    }
    if let Some((_, seed_vals)) = mid_seed {
        let mid_cap = budget.mixed_split.map_or(rem_mid_repair, |(sc, _)| {
            let search_rem =
                sc.saturating_sub(clock.spent_sub_ticks().saturating_sub(budget.frame_start));
            rem_mid_repair.min(search_rem)
        });
        if mid_cap > 0 && !clock.is_frame_expired() {
            let mid_t0 = clock.spent_sub_ticks();
            let mut mid_frame = clock.push_frame_sub_ticks(mid_cap);
            let mid_out = walk_sat::run_walk_sat_from_seed_in_suite(
                km,
                Some(ctx.st),
                seed_vals,
                lp_policy,
                walk_sat::WalkSatSuiteOpts {
                    cfg: walk_sat::WalkSatConfig::default()
                        .with_frame_budget(Some(mid_cap))
                        .with_lp_cost_hint(ctx.cfg.lp_cost_hint_sub_ticks),
                    local_boxes: ctx.opts.local_boxes,
                    defer_completion: ctx.opts.defer_completion,
                    active_slot: ctx.opts.active_slot,
                    pre_lp_seed: None,
                },
                cancel,
                mid_frame.clock_mut(),
            )?;
            let _ = mid_frame.finish();
            *mid_repair_spent_sub =
                mid_repair_spent_sub.saturating_add(clock.spent_sub_ticks().saturating_sub(mid_t0));
            match mid_out {
                verify::completion_stage::RuleOutcome::Candidate(cand) => {
                    return Ok(Some(cand));
                }
                verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
                    for skel in list {
                        verify::completion_stage::skeleton::push_unique_skeleton(
                            skeletons, skel, clock,
                        );
                    }
                }
                verify::completion_stage::RuleOutcome::None => {}
            }
        }
    }
    Ok(None)
}
