//! Single Feasibility Pump stage loop (rounding, completion, local repair, escape, and projection).

use milp_core::{clock, problem};
use milp_model::kernel::{propagation, structure, trail};
use milp_model::policy;

use super::repair;
use super::round;
use crate as heur;
use crate::{pump_lp, row_eval, verify};

mod recovery;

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

/// How one pump stage ended.
pub(super) enum StageEnd {
    /// A verified point that ends the pump.
    Candidate(heur::PrimalCandidate),
    /// A projection spent its whole work cap without finishing. The frame holds only a few caps, so
    /// further rounds would round points that are no projections either.
    TruncatedProjection,
    /// Search share, stall limit, or an integral iterate; later stages may still run.
    Finished,
}

/// Runs one `(restart, binary_only)` Feasibility Pump stage.
pub(super) fn run_pump_stage(
    ctx: &PumpStageCtx<'_>,
    budget: &PumpStageBudget,
    state: &mut PumpStageMut<'_>,
    restart: u32,
    binary_only: bool,
    clock: &mut clock::DetClock,
) -> Result<StageEnd, heur::HeurError> {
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
    clock.record_scan(active_mask.len().max(1));

    let stage_mark = state.lp_engine.mark();
    let result: Result<StageEnd, heur::HeurError> = (|| {
        let mut visited_hashes: Vec<u64> = Vec::new();
        let mut alpha_ppm = if ctx.has_nonzero_obj && restart == 0 {
            super::PUMP_INITIAL_ALPHA_PPM
        } else {
            0
        };
        let mut stall_rounds = 0_u32;
        let mut consecutive_cycles = 0_u32;
        let mut dist_tracker = DistTracker::default();
        let mut truncated = false;
        let mut best_stage_target: Option<(usize, Vec<i64>)> = None;
        let mut rng = clock::DeterministicRng::new(
            0x4650_3230_5075_6d70_u64 ^ u64::from(binary_only) ^ (u64::from(restart) << 8),
            0,
            0,
            clock.worker(),
        );

        state.lp_engine.start_dual();
        for _ in 0..budget.rounds_limit {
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

            if max_frac_err > 1e-6 {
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
            let clock::Budgeted::Complete(target_viols) =
                row_eval::count_widened_row_violations(km, &target, clock)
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
                            return Ok(StageEnd::Candidate(cand));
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
                            verify::completion_stage::skeleton::push_unique_skeleton(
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
                let mut repair_state = recovery::IntervalRepairState {
                    target: &target,
                    round_near: &mut round_near,
                    best_stage_target: &mut best_stage_target,
                    repair_cooldown_sub: &mut repair_cooldown_sub,
                    last_repair_sub: &mut last_repair_sub,
                    need_perturb: &mut need_perturb,
                    alpha_ppm,
                };
                match recovery::try_interval_repair_step(
                    ctx,
                    budget,
                    state,
                    &mut repair_state,
                    clock,
                )? {
                    recovery::IntervalRepairOutcome::Continue => {}
                    recovery::IntervalRepairOutcome::BreakStage => break,
                    recovery::IntervalRepairOutcome::ReturnCandidate(cand) => {
                        return Ok(StageEnd::Candidate(cand));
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
            let h = verify::check::hash_int_values(&target, active_mask.iter().copied());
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
                if let Some(cand) = recovery::try_mid_pump_escape(
                    ctx,
                    budget,
                    lp_policy,
                    recovery::MidPumpEscapeInput {
                        target: &target,
                        round_near: round_near.take(),
                        best_stage_target: &best_stage_target,
                        rem_mid_repair,
                    },
                    state.mid_repair_spent_sub,
                    state.skeletons,
                    clock,
                )? {
                    return Ok(StageEnd::Candidate(cand));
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
                    dist_tracker.reset();
                } else if need_perturb {
                    dist_tracker.reset();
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
            let proj_out = round::run_projection_step(
                state.lp_engine,
                proj_ctx,
                cancel,
                proj_frame.clock_mut(),
            )?;
            let _ = proj_frame.finish();
            let next_lp_opt = match proj_out.status {
                pump_lp::ProjectionStatus::Truncated => {
                    truncated = true;
                    break;
                }
                pump_lp::ProjectionStatus::Optimal | pump_lp::ProjectionStatus::Stopped => {
                    proj_out.point
                }
            };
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
                        >= early_stall_budget(
                            stall_work_budget,
                            state.best_cand.is_none(),
                            dist_tracker.non_dec_rounds,
                            min_stall_rounds,
                        )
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
            let (improved_best, next_alpha) = dist_tracker.observe(
                dist,
                alpha_ppm,
                &mut stall_rounds,
                state.best_cand.is_none(),
            );
            if improved_best {
                consecutive_cycles = 0;
                last_dist_improve_sub = clock.spent_sub_ticks();
            }
            alpha_ppm = next_alpha;
            *state.cur_lp = next_lp;
            if alpha_ppm == 0
                && stall_rounds >= min_stall_rounds
                && clock
                    .spent_sub_ticks()
                    .saturating_sub(last_dist_improve_sub)
                    >= early_stall_budget(
                        stall_work_budget,
                        state.best_cand.is_none(),
                        dist_tracker.non_dec_rounds,
                        min_stall_rounds,
                    )
            {
                break;
            }
        }

        let _ = ncols;
        if !binary_only
            && state.best_cand.is_none()
            && state.skeletons.is_empty()
            && !clock.is_frame_expired()
            && !clock::CancelToken::any_cancelled(cancel)
            && let Some((_, fallback)) = best_stage_target
            && let Some(cand) = recovery::run_fallback_sweep(ctx, budget, state, fallback, clock)?
        {
            return Ok(StageEnd::Candidate(cand));
        }

        Ok(if truncated {
            StageEnd::TruncatedProjection
        } else {
            StageEnd::Finished
        })
    })();
    resolve_stage_unwind(result, state.lp_engine.undo(stage_mark))
}

#[derive(Default)]
struct DistTracker {
    prev_dist: Option<f64>,
    best_dist: Option<f64>,
    non_dec_rounds: u32,
}

impl DistTracker {
    const fn reset(&mut self) {
        self.prev_dist = None;
        self.best_dist = None;
        self.non_dec_rounds = 0;
    }

    fn observe(
        &mut self,
        dist: f64,
        alpha_ppm: u32,
        stall_rounds: &mut u32,
        no_pump_candidate: bool,
    ) -> (bool, u32) {
        // Count rounds whose L1 distance improved by 1% or less.
        if self.prev_dist.is_some_and(|p| dist >= p * 0.99) {
            self.non_dec_rounds = self.non_dec_rounds.saturating_add(1);
        } else {
            self.non_dec_rounds = 0;
        }
        self.prev_dist = Some(dist);
        let improved_best = if self.best_dist.is_none_or(|b| dist < b * 0.9) {
            self.best_dist = Some(dist);
            *stall_rounds = 0;
            true
        } else {
            *stall_rounds = stall_rounds.saturating_add(1);
            false
        };
        let next_alpha = if no_pump_candidate && alpha_ppm > 0 && self.non_dec_rounds >= 2 {
            0
        } else {
            round::next_alpha_ppm(alpha_ppm, *stall_rounds, super::PUMP_ALPHA_DECAY_PER_MILLE)
        };
        (improved_best, next_alpha)
    }
}

fn early_stall_budget(
    stall_work_budget: u64,
    no_pump_candidate: bool,
    non_dec_rounds: u32,
    min_stall_rounds: u32,
) -> u64 {
    if no_pump_candidate && non_dec_rounds >= (min_stall_rounds / 2).max(2) {
        (stall_work_budget / 2).max(1)
    } else {
        stall_work_budget
    }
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

    #[test]
    fn early_stall_budget_halves_only_on_non_decreasing_no_pump_candidate_stages() {
        assert_eq!(super::early_stall_budget(1_000, false, 10, 6), 1_000);
        assert_eq!(super::early_stall_budget(1_000, true, 2, 6), 1_000);
        assert_eq!(super::early_stall_budget(1_000, true, 3, 6), 500);
        assert_eq!(super::early_stall_budget(1_000, true, 4, 10), 1_000);
        assert_eq!(super::early_stall_budget(1_000, true, 5, 10), 500);
        assert_eq!(super::early_stall_budget(1, true, 6, 6), 1);
    }

    #[test]
    fn dist_tracker_drops_alpha_after_two_non_decreasing_rounds_and_resets_on_perturb() {
        let mut tracker = super::DistTracker::default();
        let mut stall = 0_u32;

        // Round 0 establishes baseline distance; alpha decays normally.
        let (improved, alpha) = tracker.observe(10.0, 500, &mut stall, true);
        assert!(improved);
        assert_eq!(tracker.non_dec_rounds, 0);
        assert_eq!(alpha, 375);

        // Round 1 improves by <= 1% (10.0 -> 9.95): non_dec_rounds = 1, alpha decays normally.
        let (improved, alpha) = tracker.observe(9.95, alpha, &mut stall, true);
        assert!(!improved);
        assert_eq!(tracker.non_dec_rounds, 1);
        assert!(alpha > 0);

        // Round 2 improves by <= 1% (9.95 -> 10.2): non_dec_rounds = 2, alpha drops to 0.
        let (_, alpha_dropped) = tracker.observe(10.2, alpha, &mut stall, true);
        assert_eq!(tracker.non_dec_rounds, 2);
        assert_eq!(alpha_dropped, 0);

        // When the pump already holds a candidate, objective blending is not zeroed early.
        let mut with_cand = super::DistTracker::default();
        let mut stall_c = 0_u32;
        let (_, a) = with_cand.observe(10.0, 500, &mut stall_c, false);
        let (_, a) = with_cand.observe(10.0, a, &mut stall_c, false);
        let (_, a) = with_cand.observe(10.0, a, &mut stall_c, false);
        assert_eq!(with_cand.non_dec_rounds, 2);
        assert!(a > 0);

        // Perturbation reset clears prev_dist, best_dist, and non_dec_rounds together.
        tracker.reset();
        assert_eq!(tracker.prev_dist, None);
        assert_eq!(tracker.best_dist, None);
        assert_eq!(tracker.non_dec_rounds, 0);
        assert_eq!(
            super::early_stall_budget(1_000, true, tracker.non_dec_rounds, 6),
            1_000
        );
    }

    #[test]
    fn stage_preserves_best_cand_on_truncation() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            origin,
        )
        .expect("r1");
        b.add_linear(
            [(x1, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            origin,
        )
        .expect("r2");
        b.add_linear(
            [(x0, 1_i64), (x2, 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            origin,
        )
        .expect("r3");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 2_i64), (x2, 3_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km =
            std::sync::Arc::new(model::Model::from_problem(&b.build().expect("prob")).expect("km"));
        let mut clk =
            milp_core::clock::DetClock::new(milp_core::clock::WorkerId::MAIN, Default::default());
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
        let mut trial_trail = milp_model::kernel::trail::Trail::from_model(&km);
        let mut prop =
            milp_model::kernel::propagation::Propagation::new(std::sync::Arc::clone(&km));
        let mut lp_policy = policy::LpBridgePolicy::default();
        lp_policy.node_work_cap = policy::DetBudget::from_sub_ticks(1);
        let mut lp_engine = pump_lp::ProjectionLp::new(&km, lp_policy).expect("lp");
        let mut cur_lp = vec![0.5, 0.5, 0.5];
        let mut comp_state = super::super::repair::PumpCompletionState {
            tried: std::collections::BTreeSet::new(),
            best_near: None,
        };
        let saved = heur::PrimalCandidate {
            values: vec![
                milp_exact::number::Rational::from(1),
                milp_exact::number::Rational::from(0),
                milp_exact::number::Rational::from(0),
            ],
            objective: milp_exact::number::Rational::from(42),
            source: heur::CandidateSource::FeasibilityPump,
            rule: Some(heur::RuleFamily::FeasibilityPump),
        };
        let mut best_cand = Some(saved.clone());
        let mut skeletons = Vec::new();
        let mut mid_repair_spent_sub = 0_u64;
        let verify_ctx = super::super::repair::PumpVerifyCtx {
            km: &km,
            lp_policy: &lp_policy,
            comp_target: crate::verify::completion_stage::CompletionTarget::new(
                heur::CandidateSource::FeasibilityPump,
                Some(heur::RuleFamily::FeasibilityPump),
                true,
                0,
            ),
            lp_cost_hint_sub_ticks: None,
            cancel: None,
        };
        let opts = super::super::PumpSuiteOpts {
            shared_model: None,
            root_prop: None,
            local_boxes: None,
            defer_completion: true,
            active_slot: 0,
        };
        let cfg = super::super::PumpConfig::default();
        let stage_ctx = super::PumpStageCtx {
            verify_ctx: &verify_ctx,
            st: &st,
            opts: &opts,
            cfg: &cfg,
            obj_i64: &[1, 2, 3],
            obj_coeffs: &[1.0, 2.0, 3.0],
            obj_norm: 14.0_f64.sqrt(),
            level_id: problem::objective::LevelId::new(0),
            has_nonzero_obj: true,
            has_general_ints: false,
            has_continuous: false,
        };
        let stage_budget = super::PumpStageBudget {
            frame_start: 0,
            frame_total_budget: 1_000_000,
            mixed_split: None,
            pivots_cap: 64,
            rounds_limit: 4,
            prop_round_cap: 10_000,
            mid_repair_budget_sub: 0,
            nnz: 6,
        };
        let mut stage_mut = super::PumpStageMut {
            trial_trail: &mut trial_trail,
            prop: &mut prop,
            lp_engine: &mut lp_engine,
            cur_lp: &mut cur_lp,
            comp_state: &mut comp_state,
            best_cand: &mut best_cand,
            skeletons: &mut skeletons,
            mid_repair_spent_sub: &mut mid_repair_spent_sub,
        };
        let end = super::run_pump_stage(
            &stage_ctx,
            &stage_budget,
            &mut stage_mut,
            0,
            false,
            &mut clk,
        )
        .expect("stage ok");
        assert!(matches!(end, super::StageEnd::TruncatedProjection));
        assert_eq!(
            best_cand.as_ref().map(|c| &c.objective),
            Some(&saved.objective)
        );
    }
}
