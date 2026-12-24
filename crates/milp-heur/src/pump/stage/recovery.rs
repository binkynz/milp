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

/// Whether a repaired point goes on to completion. On an expired frame only a satisfying point
/// does, and only when completing it starts no LP: pure-integer models certify it directly, and
/// deferred completion leaves the LP to a later frame.
fn may_complete(ctx: &super::PumpStageCtx<'_>, satisfied: bool, clock: &clock::DetClock) -> bool {
    if clock.is_frame_expired() {
        satisfied && (!ctx.has_continuous || ctx.opts.defer_completion)
    } else {
        satisfied || ctx.has_continuous
    }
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
        if clock.is_frame_expired() && !may_complete(ctx, repaired_sat, clock) {
            return Ok(IntervalRepairOutcome::BreakStage);
        }
    }
    if may_complete(ctx, repaired_sat, clock) {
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
    if may_complete(ctx, fallback_sat, clock) {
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use milp_core::{clock, problem};
    use milp_model::kernel::{model, propagation, structure, trail};
    use milp_model::policy;

    use super::super::super::{self as pump, repair};
    use crate::{self as heur, pump_lp, verify};

    #[derive(Clone, Copy, Debug)]
    enum Step {
        IntervalRepair,
        FallbackSweep,
    }

    fn new_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
    }

    fn completion_target() -> verify::completion_stage::CompletionTarget {
        verify::completion_stage::CompletionTarget::new(
            heur::CandidateSource::FeasibilityPump,
            Some(heur::RuleFamily::FeasibilityPump),
            false,
            0,
        )
    }

    /// Work [`repair::try_complete_pump_point`] spends to certify `vals` on an unlimited clock.
    fn certification_work(km: &model::Model, vals: &[i64]) -> u64 {
        let lp_policy = policy::LpBridgePolicy::default();
        let ctx = repair::PumpVerifyCtx {
            km,
            lp_policy: &lp_policy,
            comp_target: completion_target(),
            lp_cost_hint_sub_ticks: None,
            cancel: None,
        };
        let mut state = repair::PumpCompletionState {
            tried: BTreeSet::new(),
            best_near: None,
        };
        let mut clk = new_clock();
        let out = repair::try_complete_pump_point(&ctx, vals, &mut state, &mut clk);
        assert!(matches!(
            out.expect("certify"),
            repair::PumpCompletionOutcome::Candidate(_)
        ));
        clk.spent_sub_ticks()
    }

    /// Runs one recovery step from the all-zero point inside a frame of `cap` sub-ticks and
    /// returns the candidate it leaves with the work it spent.
    fn run_step(
        km: &Arc<model::Model>,
        step: Step,
        cap: u64,
    ) -> Option<(heur::PrimalCandidate, u64)> {
        let mut setup = new_clock();
        let st = structure::Structure::extract_from_model(km, &mut setup);
        let lp_policy = policy::LpBridgePolicy::default();
        let verify_ctx = repair::PumpVerifyCtx {
            km,
            lp_policy: &lp_policy,
            comp_target: completion_target(),
            lp_cost_hint_sub_ticks: None,
            cancel: None,
        };
        let opts = pump::PumpSuiteOpts {
            shared_model: None,
            root_prop: None,
            local_boxes: None,
            defer_completion: false,
            active_slot: 0,
        };
        let cfg = pump::PumpConfig::default();
        let zeros = vec![0_i64; km.num_cols()];
        let zeros_f64 = vec![0.0_f64; km.num_cols()];
        let ctx = super::super::PumpStageCtx {
            verify_ctx: &verify_ctx,
            st: &st,
            opts: &opts,
            cfg: &cfg,
            obj_i64: &zeros,
            obj_coeffs: &zeros_f64,
            obj_norm: 0.0,
            level_id: problem::objective::LevelId::new(0),
            has_nonzero_obj: false,
            has_general_ints: false,
            has_continuous: false,
        };
        let budget = super::super::PumpStageBudget {
            frame_start: 0,
            frame_total_budget: u64::MAX / 8,
            mixed_split: None,
            pivots_cap: 64,
            rounds_limit: 4,
            prop_round_cap: 10_000,
            mid_repair_budget_sub: 0,
            nnz: 10,
        };
        let mut trial_trail = trail::Trail::from_model(km);
        let mut prop = propagation::Propagation::new(Arc::clone(km));
        let mut lp_engine = pump_lp::ProjectionLp::new(km, lp_policy).expect("lp");
        let mut cur_lp = zeros_f64.clone();
        let mut comp_state = repair::PumpCompletionState {
            tried: BTreeSet::new(),
            best_near: None,
        };
        let mut best_cand = None;
        let mut skeletons = Vec::new();
        let mut mid_repair_spent_sub = 0_u64;
        let mut state = super::super::PumpStageMut {
            trial_trail: &mut trial_trail,
            prop: &mut prop,
            lp_engine: &mut lp_engine,
            cur_lp: &mut cur_lp,
            comp_state: &mut comp_state,
            best_cand: &mut best_cand,
            skeletons: &mut skeletons,
            mid_repair_spent_sub: &mut mid_repair_spent_sub,
        };
        let mut clk = new_clock();
        let mut frame = clk.push_frame_sub_ticks(cap);
        match step {
            Step::IntervalRepair => {
                let mut repair_state = super::IntervalRepairState {
                    target: &zeros,
                    round_near: &mut None,
                    best_stage_target: &mut None,
                    repair_cooldown_sub: &mut 0,
                    last_repair_sub: &mut 0,
                    need_perturb: &mut false,
                    alpha_ppm: 0,
                };
                let _ = super::try_interval_repair_step(
                    &ctx,
                    &budget,
                    &mut state,
                    &mut repair_state,
                    frame.clock_mut(),
                )
                .expect("repair ok");
            }
            Step::FallbackSweep => {
                let direct = super::run_fallback_sweep(
                    &ctx,
                    &budget,
                    &mut state,
                    zeros.clone(),
                    frame.clock_mut(),
                )
                .expect("fallback ok");
                assert!(direct.is_none(), "pure-integer points stay in the state");
            }
        }
        let spent = frame.finish();
        best_cand.map(|cand| (cand, spent))
    }

    #[test]
    fn recovery_certifies_a_pure_integer_repair_that_spent_the_frame() {
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..6).map(|_| b.add_binary().expect("x")).collect();
        for (tag, pair) in cols.windows(2).enumerate() {
            b.add_linear(
                pair.iter().map(|&c| (c, 1_i64)),
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(tag).expect("tag"),
                )),
            )
            .expect("cover");
        }
        let km = Arc::new(model::Model::from_problem(&b.build().expect("prob")).expect("km"));

        let unit = clock::FamilyWeights::default().charge_for(clock::CounterFamily::Polish, 1);
        for step in [Step::IntervalRepair, Step::FallbackSweep] {
            let (cap, cand, spent) = (1..10_000_u64)
                .find_map(|k| {
                    let cap = k.saturating_mul(unit);
                    run_step(&km, step, cap).map(|(cand, spent)| (cap, cand, spent))
                })
                .expect("a large enough frame repairs the point");
            let one = milp_exact::number::Rational::from(1_i64);
            let vals: Vec<i64> = cand.values.iter().map(|v| i64::from(*v == one)).collect();
            assert!(
                spent.saturating_sub(cap) >= certification_work(&km, &vals),
                "{step:?}: the smallest frame that yields a point expires before certification: \
                 spent {spent} of {cap}"
            );
        }
    }
}
