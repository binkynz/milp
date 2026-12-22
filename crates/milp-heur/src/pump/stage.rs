//! Single Feasibility Pump stage loop (rounding, completion, local repair, escape, and projection).

use milp_core::{clock, problem};
use milp_model::kernel::{propagation, structure, trail};
use milp_model::policy;

use super::repair;
use super::round;
use crate as heur;
use crate::{interval_sweep, pump_lp, row_eval, verify, walk_sat};

pub(super) struct PumpStageCtx<'a> {
    pub(super) verify_ctx: &'a repair::PumpVerifyCtx<'a>,
    pub(super) st: &'a structure::Structure,
    pub(super) opts: &'a super::PumpSuiteOpts<'a>,
    pub(super) cfg: &'a super::PumpConfig,
    pub(super) obj_i64: &'a [i64],
    pub(super) obj_coeffs: &'a [f64],
    pub(super) obj_norm: f64,
    pub(super) level_id: problem::objective::LevelId,
    pub(super) has_nonzero_obj: bool,
    pub(super) has_general_ints: bool,
    pub(super) has_continuous: bool,
}

pub(super) struct PumpStageBudget {
    pub(super) frame_start: u64,
    pub(super) frame_total_budget: u64,
    pub(super) mixed_split: Option<(u64, u64)>,
    pub(super) pivots_cap: u32,
    pub(super) rounds_limit: u32,
    pub(super) prop_round_cap: u64,
    pub(super) mid_repair_budget_sub: u64,
    pub(super) nnz: u64,
}

pub(super) struct PumpStageMut<'a> {
    pub(super) trial_trail: &'a mut trail::Trail,
    pub(super) prop: &'a mut propagation::Propagation,
    pub(super) lp_engine: &'a mut pump_lp::ProjectionLp,
    pub(super) cur_lp: &'a mut Vec<f64>,
    pub(super) comp_state: &'a mut repair::PumpCompletionState,
    pub(super) best_cand: &'a mut Option<heur::PrimalCandidate>,
    pub(super) skeletons: &'a mut Vec<verify::PendingSkeleton>,
    pub(super) mid_repair_spent_sub: &'a mut u64,
}

/// Runs one `(restart, binary_only)` Feasibility Pump stage.
///
/// Returns `Ok(Some(cand))` when an immediate candidate return should exit the outer pump loop.
pub(super) fn run_pump_stage(
    ctx: &PumpStageCtx<'_>,
    budget: &PumpStageBudget,
    state: &mut PumpStageMut<'_>,
    restart: u32,
    binary_only: bool,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let km = ctx.verify_ctx.km;
    let lp_policy: &policy::LpBridgePolicy = ctx.verify_ctx.lp_policy;
    let cancel = ctx.verify_ctx.cancel;
    let ncols = km.num_cols();

    let stall_work_budget = if binary_only || !ctx.has_general_ints {
        (budget.frame_total_budget / 2).max(1)
    } else {
        (budget.frame_total_budget.saturating_mul(2) / 3).max(1)
    };
    let min_stall_rounds = if binary_only || !ctx.has_general_ints {
        super::PUMP_MIN_STALL_ROUNDS_BINARY
    } else {
        super::PUMP_MIN_STALL_ROUNDS_GENERAL
    };
    let mut last_dist_improve_sub = clock.spent_sub_ticks();
    let mut last_repair_sub = clock.spent_sub_ticks();
    let mut repair_cooldown_sub =
        clock::DetClock::work_units_to_sub_ticks(budget.nnz.saturating_mul(4).clamp(1_024, 16_384));

    let active_mask: Vec<bool> = km
        .columns()
        .iter()
        .map(|spec| {
            if binary_only {
                spec.binary
            } else {
                spec.integrality == problem::column::Integrality::Integer
            }
        })
        .collect();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(active_mask.len().max(1)).unwrap_or(u64::MAX),
    );

    let stage_mark = state.lp_engine.mark();
    let result: Result<Option<heur::PrimalCandidate>, heur::HeurError> = (|| {
        let mut visited_hashes: Vec<u64> = Vec::new();
        let mut alpha_ppm = if ctx.has_nonzero_obj && restart == 0 {
            super::PUMP_INITIAL_ALPHA_PPM
        } else {
            0
        };
        let mut stall_rounds = 0_u32;
        let mut consecutive_cycles = 0_u32;
        let mut best_dist: Option<f64> = None;
        let mut best_stage_target: Option<(usize, Vec<i64>)> = None;
        let mut rng = clock::DeterministicRng::new(
            0x4650_3230_5075_6d70_u64 ^ u64::from(binary_only) ^ (u64::from(restart) << 8),
            0,
            0,
            clock.worker(),
        );

        for round in 0..budget.rounds_limit {
            let search_rem = budget.mixed_split.map(|(search_cap, _)| {
                search_cap
                    .saturating_sub(clock.spent_sub_ticks().saturating_sub(budget.frame_start))
            });
            if clock.is_frame_expired()
                || search_rem == Some(0)
                || clock::CancelToken::any_cancelled(cancel)
            {
                break;
            }

            let target_ctx = round::RoundTargetCtx {
                km,
                st: ctx.st,
                trial_trail: state.trial_trail,
                cur_lp: state.cur_lp,
                active_mask: &active_mask,
                stall_rounds,
                consecutive_cycles,
            };
            let (mut target, max_frac_err) =
                round::build_rounded_target(&target_ctx, &mut rng, clock);

            if round > 0 && max_frac_err > 1e-6 {
                let mut rp_ctx = round::PropagatedRoundCtx {
                    km,
                    st: ctx.st,
                    level_id: ctx.level_id,
                    trial_trail: state.trial_trail,
                    prop: state.prop,
                    cur_lp: state.cur_lp,
                    active_mask: &active_mask,
                    prop_round_cap: budget.prop_round_cap,
                };
                let _ = round::round_propagated(&mut rp_ctx, &mut target, clock)?;
            }

            let mut need_perturb = false;
            let mut round_near: Option<(usize, Vec<i64>)> = None;
            let Some(target_viols) = row_eval::count_widened_row_violations(km, &target, clock)
            else {
                break;
            };
            if target_viols > 0 {
                state.comp_state.record_near(target_viols, &target);
                round_near = Some((target_viols, target.clone()));
                if best_stage_target
                    .as_ref()
                    .is_none_or(|(bv, _)| target_viols < *bv)
                {
                    best_stage_target = Some((target_viols, target.clone()));
                }
            }
            if target_viols == 0
                || (max_frac_err <= 1e-6
                    && ctx.has_continuous
                    && (!binary_only || !ctx.has_general_ints))
            {
                match repair::try_complete_pump_point(
                    ctx.verify_ctx,
                    &target,
                    state.comp_state,
                    clock,
                )? {
                    repair::PumpCompletionOutcome::Candidate(cand) => {
                        if !ctx.opts.defer_completion && ctx.has_continuous {
                            return Ok(Some(cand));
                        }
                        let better = state
                            .best_cand
                            .as_ref()
                            .is_none_or(|prev| cand.objective < prev.objective);
                        if better {
                            *state.best_cand = Some(cand);
                        }
                        if max_frac_err <= 1e-6 || alpha_ppm == 0 {
                            break;
                        }
                    }
                    repair::PumpCompletionOutcome::PendingSkeletons(list) => {
                        for skel in list {
                            verify::completion_stage::push_unique_skeleton(
                                state.skeletons,
                                skel,
                                clock,
                            );
                        }
                        if max_frac_err <= 1e-6 || alpha_ppm == 0 {
                            break;
                        }
                    }
                    repair::PumpCompletionOutcome::InfeasibleOrSkipped => {
                        if !ctx.opts.defer_completion && ctx.has_continuous {
                            need_perturb = true;
                        }
                    }
                    repair::PumpCompletionOutcome::NotTried => {}
                }
                if max_frac_err <= 1e-6 && binary_only && !need_perturb {
                    // Stage 0 binaries are already integral, yet did not extend to a full
                    // feasible point; advance to Stage 1 without locking binary fixings.
                    break;
                }
            }

            // Try coordinate interval repair on close iterates or when DetClock repair cooldown elapses.
            let repair_due = max_frac_err <= 0.25
                || clock.spent_sub_ticks().saturating_sub(last_repair_sub) >= repair_cooldown_sub;
            if !binary_only
                && target_viols > 0
                && state.best_cand.is_none()
                && state.skeletons.is_empty()
                && repair_due
            {
                let mut repaired = target.clone();
                let r_rem = budget.mixed_split.map(|(search_cap, _)| {
                    search_cap
                        .saturating_sub(clock.spent_sub_ticks().saturating_sub(budget.frame_start))
                });
                let mut repaired_sat = false;
                if r_rem != Some(0) && !clock.is_frame_expired() {
                    let sweep_t0 = clock.spent_sub_ticks();
                    let sweep_est = clock::DetClock::work_units_to_sub_ticks(
                        budget.nnz.saturating_mul(2).max(1_024),
                    );
                    let fixed_sweep_cap = (budget.frame_total_budget / 8)
                        .max(sweep_est.min(budget.frame_total_budget / 4))
                        .max(1);
                    let sweep_cap = r_rem
                        .map_or(fixed_sweep_cap, |sr| fixed_sweep_cap.min(sr))
                        .max(1);
                    let mut rframe = clock.push_frame_sub_ticks(sweep_cap);
                    if let Some(mut inc) = row_eval::IncrementalRows::from_model_widened_continuous(
                        km,
                        &repaired,
                        &mut rframe,
                    ) {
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
                            round_near = Some((viol, repaired.clone()));
                        }
                        if best_stage_target.as_ref().is_none_or(|(bv, _)| viol < *bv) {
                            best_stage_target = Some((viol, repaired.clone()));
                        }
                    }
                    let _ = rframe.finish();
                    let sweep_spent = clock.spent_sub_ticks().saturating_sub(sweep_t0);
                    repair_cooldown_sub = sweep_spent.saturating_mul(4).max(1);
                    last_repair_sub = clock.spent_sub_ticks();
                    if clock.is_frame_expired() {
                        break;
                    }
                }
                if !clock.is_frame_expired() && (repaired_sat || ctx.has_continuous) {
                    match repair::try_complete_pump_point(
                        ctx.verify_ctx,
                        &repaired,
                        state.comp_state,
                        clock,
                    )? {
                        repair::PumpCompletionOutcome::Candidate(cand) => {
                            if !ctx.opts.defer_completion && ctx.has_continuous {
                                return Ok(Some(cand));
                            }
                            let better = state
                                .best_cand
                                .as_ref()
                                .is_none_or(|prev| cand.objective < prev.objective);
                            if better {
                                *state.best_cand = Some(cand);
                            }
                            if alpha_ppm == 0 {
                                break;
                            }
                        }
                        repair::PumpCompletionOutcome::PendingSkeletons(list) => {
                            for skel in list {
                                verify::completion_stage::push_unique_skeleton(
                                    state.skeletons,
                                    skel,
                                    clock,
                                );
                            }
                            if alpha_ppm == 0 {
                                break;
                            }
                        }
                        repair::PumpCompletionOutcome::InfeasibleOrSkipped => {
                            if !ctx.opts.defer_completion && ctx.has_continuous {
                                need_perturb = true;
                            }
                        }
                        repair::PumpCompletionOutcome::NotTried => {}
                    }
                }
            }

            let proj_rem = budget.mixed_split.map(|(search_cap, _)| {
                search_cap
                    .saturating_sub(clock.spent_sub_ticks().saturating_sub(budget.frame_start))
            });
            if clock.is_frame_expired()
                || proj_rem == Some(0)
                || clock::CancelToken::any_cancelled(cancel)
            {
                break;
            }

            // Detect cycles cleanly via sorted hash set; try DetClock-bounded mid-pump jump escape
            // before perturbing non-zero deviation active columns.
            let h = round::hash_int_vector(&target, &active_mask);
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(active_mask.len().div_ceil(16).max(1)).unwrap_or(1),
            );
            let cycled = visited_hashes.binary_search(&h).is_ok();
            let rem_mid_repair = budget
                .mid_repair_budget_sub
                .saturating_sub(*state.mid_repair_spent_sub);
            if (alpha_ppm == 0 || stall_rounds > 0)
                && cycled
                && rem_mid_repair > 0
                && !clock.is_frame_expired()
                && !clock::CancelToken::any_cancelled(cancel)
            {
                if let Some(cand) = try_mid_pump_escape(
                    ctx,
                    budget,
                    lp_policy,
                    MidPumpEscapeInput {
                        target: &target,
                        round_near: round_near.take(),
                        best_stage_target: &best_stage_target,
                        rem_mid_repair,
                    },
                    state.mid_repair_spent_sub,
                    state.skeletons,
                    clock,
                )? {
                    return Ok(Some(cand));
                }
                if !state.skeletons.is_empty() {
                    break;
                }
            }
            if need_perturb || cycled {
                if let Err(pos) = visited_hashes.binary_search(&h) {
                    visited_hashes.insert(pos, h);
                }
                consecutive_cycles = consecutive_cycles.saturating_add(1);
                let full_restart = consecutive_cycles >= 3;
                let mut perturb = round::PerturbContext {
                    km,
                    trial_trail: state.trial_trail,
                    cur_lp: state.cur_lp,
                    active_mask: &active_mask,
                    min_flips: super::PUMP_MIN_PERTURBATION_FLIPS,
                    max_flips: super::PUMP_MAX_PERTURBATION_FLIPS,
                    full_restart,
                    target: &mut target,
                    rng: &mut rng,
                };
                round::perturb_cycling_target(&mut perturb, clock);
                if full_restart {
                    consecutive_cycles = 0;
                    best_dist = None;
                } else if need_perturb {
                    best_dist = None;
                }
            } else {
                consecutive_cycles = 0;
                if let Err(pos) = visited_hashes.binary_search(&h) {
                    visited_hashes.insert(pos, h);
                }
            }

            let proj_ctx = round::ProjectionStep {
                km,
                st: ctx.st,
                target: &target,
                prev_lp: state.cur_lp,
                active_mask: &active_mask,
                alpha_ppm,
                obj_coeffs: ctx.obj_coeffs,
                obj_norm: ctx.obj_norm,
                pivots_cap: budget.pivots_cap,
            };
            let mut proj_frame = clock.push_frame_sub_ticks(proj_rem.unwrap_or(u64::MAX / 4));
            let next_lp_opt = round::run_projection_step(
                state.lp_engine,
                proj_ctx,
                cancel,
                proj_frame.clock_mut(),
            )?;
            let _ = proj_frame.finish();
            let Some(next_lp) = next_lp_opt else {
                if clock.is_frame_expired()
                    || proj_rem == Some(0)
                    || clock::CancelToken::any_cancelled(cancel)
                {
                    break;
                }
                stall_rounds = stall_rounds.saturating_add(1);
                alpha_ppm = round::next_alpha_ppm(
                    alpha_ppm,
                    stall_rounds,
                    super::PUMP_ALPHA_DECAY_PER_MILLE,
                );
                if alpha_ppm == 0
                    && stall_rounds >= min_stall_rounds
                    && clock
                        .spent_sub_ticks()
                        .saturating_sub(last_dist_improve_sub)
                        >= stall_work_budget
                {
                    break;
                }
                let mut perturb = round::PerturbContext {
                    km,
                    trial_trail: state.trial_trail,
                    cur_lp: state.cur_lp,
                    active_mask: &active_mask,
                    min_flips: super::PUMP_MIN_PERTURBATION_FLIPS,
                    max_flips: super::PUMP_MAX_PERTURBATION_FLIPS,
                    full_restart: false,
                    target: &mut target,
                    rng: &mut rng,
                };
                round::perturb_cycling_target(&mut perturb, clock);
                continue;
            };

            let dist: f64 = km
                .columns()
                .iter()
                .enumerate()
                .filter(|(c, _)| active_mask.get(*c).copied().unwrap_or(false))
                .map(|(c, _)| {
                    let lv = next_lp.get(c).copied().unwrap_or(0.0);
                    let tv = target.get(c).copied().unwrap_or(0) as f64;
                    (lv - tv).abs()
                })
                .sum();
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(active_mask.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            if best_dist.is_none_or(|b| dist < b * 0.9) {
                best_dist = Some(dist);
                stall_rounds = 0;
                consecutive_cycles = 0;
                last_dist_improve_sub = clock.spent_sub_ticks();
            } else {
                stall_rounds = stall_rounds.saturating_add(1);
            }
            alpha_ppm =
                round::next_alpha_ppm(alpha_ppm, stall_rounds, super::PUMP_ALPHA_DECAY_PER_MILLE);
            *state.cur_lp = next_lp;
            if alpha_ppm == 0
                && stall_rounds >= min_stall_rounds
                && clock
                    .spent_sub_ticks()
                    .saturating_sub(last_dist_improve_sub)
                    >= stall_work_budget
            {
                break;
            }
        }

        let _ = ncols;
        if !binary_only
            && state.best_cand.is_none()
            && state.skeletons.is_empty()
            && !clock.is_frame_expired()
            && let Some((_, mut fallback)) = best_stage_target
        {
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
                if let Some(mut inc) = row_eval::IncrementalRows::from_model_widened_continuous(
                    km,
                    &fallback,
                    &mut fframe,
                ) {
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
                match repair::try_complete_pump_point(
                    ctx.verify_ctx,
                    &fallback,
                    state.comp_state,
                    clock,
                )? {
                    repair::PumpCompletionOutcome::Candidate(cand) => {
                        if !ctx.opts.defer_completion && ctx.has_continuous {
                            return Ok(Some(cand));
                        }
                        *state.best_cand = Some(cand);
                    }
                    repair::PumpCompletionOutcome::PendingSkeletons(list) => {
                        for skel in list {
                            verify::completion_stage::push_unique_skeleton(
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
        }

        Ok(None)
    })();
    resolve_stage_unwind(result, state.lp_engine.undo(stage_mark))
}

fn resolve_stage_unwind<T>(
    result: Result<T, heur::HeurError>,
    undo: Result<(), milp_model::lp_bridge::session::SessionError>,
) -> Result<T, heur::HeurError> {
    match (result, undo) {
        (Ok(val), Ok(())) => Ok(val),
        (Err(err), Ok(())) => Err(err),
        (Ok(_), Err(undo_err)) => Err(undo_err.into()),
        (Err(err), Err(undo_err)) => {
            if matches!(
                undo_err,
                milp_model::lp_bridge::session::SessionError::Trail {
                    error: milp_simplex::session::trail::Error::Invariant(_)
                        | milp_simplex::session::trail::Error::Stale { .. }
                        | milp_simplex::session::trail::Error::Foreign { .. },
                }
            ) {
                Err(undo_err.into())
            } else {
                Err(err)
            }
        }
    }
}

struct MidPumpEscapeInput<'a> {
    target: &'a [i64],
    round_near: Option<(usize, Vec<i64>)>,
    best_stage_target: &'a Option<(usize, Vec<i64>)>,
    rem_mid_repair: u64,
}

fn try_mid_pump_escape(
    ctx: &PumpStageCtx<'_>,
    budget: &PumpStageBudget,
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
                        verify::completion_stage::push_unique_skeleton(skeletons, skel, clock);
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
    use milp_core::problem;
    use milp_model::kernel::model;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    use crate::{self as heur, pump_lp};

    fn make_foreign_trail_err() -> session::SessionError {
        let mut b = problem::builder::Builder::new();
        let x = b.add_continuous(0, 1).expect("x");
        b.add_linear(
            [(x, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("r");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("p")).expect("km");
        let mut lp1 =
            pump_lp::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp1");
        let lp2 = pump_lp::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp2");
        let foreign_mark = lp2.mark();
        lp1.undo(foreign_mark).expect_err("foreign mark")
    }

    #[test]
    fn resolve_stage_unwind_preserves_trail_errors_over_solve_errors() {
        let solve_err =
            heur::HeurError::LpSession(session::SessionError::UnknownColumn { slot: 0 });
        let trail_err = make_foreign_trail_err();
        let out: Result<(), heur::HeurError> =
            super::resolve_stage_unwind(Err(solve_err), Err(trail_err.clone()));
        assert!(matches!(
            out,
            Err(heur::HeurError::LpSession(
                session::SessionError::Trail { .. }
            ))
        ));

        let non_trail_undo = session::SessionError::UnknownRow { slot: 1 };
        let solve_err2 =
            heur::HeurError::LpSession(session::SessionError::UnknownColumn { slot: 2 });
        let out2: Result<(), heur::HeurError> =
            super::resolve_stage_unwind(Err(solve_err2), Err(non_trail_undo));
        assert!(matches!(
            out2,
            Err(heur::HeurError::LpSession(
                session::SessionError::UnknownColumn { slot: 2 }
            ))
        ));
    }

    #[test]
    fn resolve_stage_unwind_handles_ok_and_single_error() {
        let ok: Result<u32, heur::HeurError> = super::resolve_stage_unwind(Ok(7), Ok(()));
        assert_eq!(ok.expect("ok"), 7);

        let err = super::resolve_stage_unwind(Ok(7_u32), Err(make_foreign_trail_err()));
        assert!(matches!(
            err,
            Err(heur::HeurError::LpSession(
                session::SessionError::Trail { .. }
            ))
        ));
    }
}
