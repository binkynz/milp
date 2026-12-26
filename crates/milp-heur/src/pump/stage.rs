//! Single Feasibility Pump stage loop (rounding, completion, local repair, escape, and projection).

use std::ops::ControlFlow;

use milp_core::{clock, problem};
use milp_model::kernel::{propagation, structure, trail};

use super::repair;
use super::round;
use crate as heur;
use crate::verify::completion_stage;
use crate::{pump_lp, row_eval, verify, walk_sat};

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

impl PumpStageCtx<'_> {
    /// Runs local search from `seed_vals` for at most `cap_sub` sub-ticks.
    pub(super) fn walk_from(
        &self,
        seed_vals: Vec<i64>,
        cap_sub: u64,
        clock: &mut clock::DetClock,
    ) -> Result<completion_stage::RuleOutcome, heur::HeurError> {
        let mut frame = clock.push_frame_sub_ticks(cap_sub);
        walk_sat::run_walk_sat_from_seed_in_suite(
            self.verify_ctx.km,
            Some(self.st),
            seed_vals,
            self.verify_ctx.lp_policy,
            walk_sat::WalkSatSuiteOpts {
                cfg: walk_sat::WalkSatConfig::default()
                    .with_frame_budget(Some(cap_sub))
                    .with_lp_cost_hint(self.cfg.lp_cost_hint_sub_ticks),
                local_boxes: self.opts.local_boxes,
                defer_completion: self.opts.defer_completion,
                active_slot: self.opts.active_slot,
                pre_lp_seed: None,
            },
            self.verify_ctx.cancel,
            frame.clock_mut(),
        )
    }

    /// Whether completions run their LP right here, so that a certified point ends the pump.
    const fn completes_inline(&self) -> bool {
        !self.opts.defer_completion && self.has_continuous
    }

    fn stopped(&self, clock: &clock::DetClock) -> bool {
        clock.is_frame_expired() || clock::CancelToken::any_cancelled(self.verify_ctx.cancel)
    }
}

impl PumpStageBudget {
    /// Search work left before the completion reserve; `None` when the frame is not split.
    fn search_left(&self, clock: &clock::DetClock) -> Option<u64> {
        super::search_remaining(self.mixed_split, self.frame_start, clock)
    }
}

impl PumpStageMut<'_> {
    const fn found_nothing(&self) -> bool {
        self.best_cand.is_none() && self.skeletons.is_empty()
    }

    fn keep_better(&mut self, cand: heur::PrimalCandidate) {
        let better = self
            .best_cand
            .as_ref()
            .is_none_or(|prev| cand.objective < prev.objective);
        if better {
            *self.best_cand = Some(cand);
        }
    }

    fn defer(&mut self, list: Vec<verify::PendingSkeleton>, clock: &mut clock::DetClock) {
        for skel in list {
            completion_stage::skeleton::push_unique_skeleton(self.skeletons, skel, clock);
        }
    }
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
    let mut stage = StageRun::new(ctx, budget, restart, binary_only, clock);
    let stage_mark = state.lp_engine.mark();
    let result = stage.run(state, clock);

    resolve_stage_unwind(result, state.lp_engine.undo(stage_mark))
}

/// Progress of one pump stage.
struct StageRun<'a> {
    ctx: &'a PumpStageCtx<'a>,
    budget: &'a PumpStageBudget,
    binary_only: bool,
    active_mask: Vec<bool>,
    rng: clock::DeterministicRng,
    visited_hashes: Vec<u64>,
    alpha_ppm: u32,
    stall_rounds: u32,
    consecutive_cycles: u32,
    dist_tracker: DistTracker,
    /// Target with the fewest violated rows so far.
    best_target: Option<(usize, Vec<i64>)>,
    last_dist_improve_sub: u64,
    last_repair_sub: u64,
    repair_cooldown_sub: u64,
}

/// The rounded target of one pump round.
struct Round {
    target: Vec<i64>,
    max_frac_err: f64,
    violated: usize,
    /// Nearest infeasible point of the round, to start local search from.
    near: Option<(usize, Vec<i64>)>,
    need_perturb: bool,
}

impl Round {
    fn is_integral(&self) -> bool {
        self.max_frac_err <= 1e-6
    }
}

/// Whether a stage goes on, or how it ends.
type StageFlow = ControlFlow<StageEnd>;

const FINISHED: StageFlow = ControlFlow::Break(StageEnd::Finished);

impl<'a> StageRun<'a> {
    fn new(
        ctx: &'a PumpStageCtx<'a>,
        budget: &'a PumpStageBudget,
        restart: u32,
        binary_only: bool,
        clock: &mut clock::DetClock,
    ) -> Self {
        let start_sub = clock.spent_sub_ticks();
        let active_mask: Vec<bool> = ctx
            .verify_ctx
            .km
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

        Self {
            ctx,
            budget,
            binary_only,
            active_mask,
            rng: clock::DeterministicRng::new(
                0x4650_3230_5075_6d70_u64 ^ u64::from(binary_only) ^ (u64::from(restart) << 8),
                0,
                0,
                clock.worker(),
            ),
            visited_hashes: Vec::new(),
            alpha_ppm: if ctx.has_nonzero_obj && restart == 0 {
                super::PUMP_INITIAL_ALPHA_PPM
            } else {
                0
            },
            stall_rounds: 0,
            consecutive_cycles: 0,
            dist_tracker: DistTracker::default(),
            best_target: None,
            last_dist_improve_sub: start_sub,
            last_repair_sub: start_sub,
            repair_cooldown_sub: clock::DetClock::work_units_to_sub_ticks(
                budget.nnz.saturating_mul(4).clamp(1_024, 16_384),
            ),
        }
    }

    /// Pumps until a round ends the stage, then sweeps the best target when nothing was found.
    fn run(
        &mut self,
        state: &mut PumpStageMut<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<StageEnd, heur::HeurError> {
        state.lp_engine.start_dual();
        let mut end = StageEnd::Finished;
        for _ in 0..self.budget.rounds_limit {
            if let ControlFlow::Break(stop) = self.round(state, clock)? {
                end = stop;
                break;
            }
        }
        if matches!(end, StageEnd::Candidate(_)) {
            return Ok(end);
        }
        if !self.binary_only
            && state.found_nothing()
            && !self.ctx.stopped(clock)
            && let Some((_, fallback)) = self.best_target.take()
            && let Some(cand) =
                recovery::run_fallback_sweep(self.ctx, self.budget, state, fallback, clock)?
        {
            return Ok(StageEnd::Candidate(cand));
        }

        Ok(end)
    }

    /// Whether this stage rounds every integer column of the model.
    const fn covers_all_integers(&self) -> bool {
        !self.binary_only || !self.ctx.has_general_ints
    }

    fn round(
        &mut self,
        state: &mut PumpStageMut<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<StageFlow, heur::HeurError> {
        if self.budget.search_left(clock) == Some(0) || self.ctx.stopped(clock) {
            return Ok(FINISHED);
        }
        let Some(mut round) = self.round_iterate(state, clock)? else {
            return Ok(FINISHED);
        };

        if round.violated == 0
            || (round.is_integral() && self.ctx.has_continuous && self.covers_all_integers())
        {
            let flow = self.complete_target(&mut round, state, clock)?;
            if flow.is_break() {
                return Ok(flow);
            }
        }
        // Try coordinate interval repair on close iterates or when DetClock repair cooldown elapses.
        let repair_due = round.max_frac_err <= 0.25
            || clock.spent_sub_ticks().saturating_sub(self.last_repair_sub)
                >= self.repair_cooldown_sub;
        if !self.binary_only && round.violated > 0 && state.found_nothing() && repair_due {
            let flow = self.repair_target(&mut round, state, clock)?;
            if flow.is_break() {
                return Ok(flow);
            }
        }

        let proj_rem = self.budget.search_left(clock);
        if proj_rem == Some(0) || self.ctx.stopped(clock) {
            return Ok(FINISHED);
        }
        let flow = self.leave_cycle(&mut round, state, clock)?;
        if flow.is_break() {
            return Ok(flow);
        }
        self.project(round, proj_rem, state, clock)
    }

    /// Rounds the current iterate and counts the rows it violates; `None` when the frame expires
    /// before the count is known.
    fn round_iterate(
        &mut self,
        state: &mut PumpStageMut<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<Round>, heur::HeurError> {
        let km = self.ctx.verify_ctx.km;
        let target_ctx = round::RoundTargetCtx {
            km,
            st: self.ctx.st,
            trial_trail: state.trial_trail,
            cur_lp: state.cur_lp,
            active_mask: &self.active_mask,
            stall_rounds: self.stall_rounds,
            consecutive_cycles: self.consecutive_cycles,
        };
        let (mut target, max_frac_err) =
            round::build_rounded_target(&target_ctx, &mut self.rng, clock);
        if max_frac_err > 1e-6 {
            let mut rp_ctx = round::PropagatedRoundCtx {
                km,
                st: self.ctx.st,
                level_id: self.ctx.level_id,
                trial_trail: state.trial_trail,
                prop: state.prop,
                cur_lp: state.cur_lp,
                active_mask: &self.active_mask,
                prop_round_cap: self.budget.prop_round_cap,
            };
            let _ = round::round_propagated(&mut rp_ctx, &mut target, clock)?;
        }

        let clock::Budgeted::Complete(violated) =
            row_eval::count_widened_row_violations(km, &target, clock)
        else {
            return Ok(None);
        };
        let mut near = None;
        if violated > 0 {
            state.comp_state.record_near(violated, &target);
            near = Some((violated, target.clone()));
            if self
                .best_target
                .as_ref()
                .is_none_or(|(bv, _)| violated < *bv)
            {
                self.best_target = Some((violated, target.clone()));
            }
        }

        Ok(Some(Round {
            target,
            max_frac_err,
            violated,
            near,
            need_perturb: false,
        }))
    }

    fn complete_target(
        &self,
        round: &mut Round,
        state: &mut PumpStageMut<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<StageFlow, heur::HeurError> {
        let settled = round.is_integral() || self.alpha_ppm == 0;
        let ctx = self.ctx;
        match repair::try_complete_pump_point(
            ctx.verify_ctx,
            &round.target,
            state.comp_state,
            clock,
        )? {
            repair::PumpCompletionOutcome::Candidate(cand) => {
                if ctx.completes_inline() {
                    return Ok(ControlFlow::Break(StageEnd::Candidate(cand)));
                }
                state.keep_better(cand);
                if settled {
                    return Ok(FINISHED);
                }
            }
            repair::PumpCompletionOutcome::PendingSkeletons(list) => {
                state.defer(list, clock);
                if settled {
                    return Ok(FINISHED);
                }
            }
            repair::PumpCompletionOutcome::InfeasibleOrSkipped => {
                round.need_perturb |= ctx.completes_inline();
            }
            repair::PumpCompletionOutcome::NotTried => {}
        }
        if round.is_integral() && self.binary_only && !round.need_perturb {
            // Stage 0 binaries are already integral, yet did not extend to a full
            // feasible point; advance to Stage 1 without locking binary fixings.
            return Ok(FINISHED);
        }

        Ok(ControlFlow::Continue(()))
    }

    fn repair_target(
        &mut self,
        round: &mut Round,
        state: &mut PumpStageMut<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<StageFlow, heur::HeurError> {
        let mut repair_state = recovery::IntervalRepairState {
            target: &round.target,
            round_near: &mut round.near,
            best_stage_target: &mut self.best_target,
            repair_cooldown_sub: &mut self.repair_cooldown_sub,
            last_repair_sub: &mut self.last_repair_sub,
            need_perturb: &mut round.need_perturb,
            alpha_ppm: self.alpha_ppm,
        };
        let repaired = recovery::try_interval_repair_step(
            self.ctx,
            self.budget,
            state,
            &mut repair_state,
            clock,
        )?;

        Ok(match repaired {
            recovery::IntervalRepairOutcome::Continue => ControlFlow::Continue(()),
            recovery::IntervalRepairOutcome::BreakStage => FINISHED,
            recovery::IntervalRepairOutcome::ReturnCandidate(cand) => {
                ControlFlow::Break(StageEnd::Candidate(cand))
            }
        })
    }

    /// Detects a repeated target through the sorted hashes of earlier ones. A cycle first tries a
    /// work-bounded local search jump, then perturbs the active columns that deviate.
    fn leave_cycle(
        &mut self,
        round: &mut Round,
        state: &mut PumpStageMut<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<StageFlow, heur::HeurError> {
        let hash = verify::check::hash_int_values(&round.target, self.active_mask.iter().copied());
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(self.active_mask.len().div_ceil(16).max(1)).unwrap_or(1),
        );
        let slot = self.visited_hashes.binary_search(&hash);
        let cycled = slot.is_ok();
        let rem_mid_repair = self
            .budget
            .mid_repair_budget_sub
            .saturating_sub(*state.mid_repair_spent_sub);
        if (self.alpha_ppm == 0 || self.stall_rounds > 0)
            && cycled
            && rem_mid_repair > 0
            && !self.ctx.stopped(clock)
        {
            let input = recovery::MidPumpEscapeInput {
                target: &round.target,
                round_near: round.near.take(),
                best_stage_target: &self.best_target,
                rem_mid_repair,
            };
            if let Some(cand) =
                recovery::try_mid_pump_escape(self.ctx, self.budget, input, state, clock)?
            {
                return Ok(ControlFlow::Break(StageEnd::Candidate(cand)));
            }
            if !state.skeletons.is_empty() {
                return Ok(FINISHED);
            }
        }

        if let Err(pos) = slot {
            self.visited_hashes.insert(pos, hash);
        }
        if !round.need_perturb && !cycled {
            self.consecutive_cycles = 0;
            return Ok(ControlFlow::Continue(()));
        }
        self.consecutive_cycles = self.consecutive_cycles.saturating_add(1);
        let full_restart = self.consecutive_cycles >= 3;
        self.perturb(&mut round.target, full_restart, state, clock);
        if full_restart {
            self.consecutive_cycles = 0;
        }
        if full_restart || round.need_perturb {
            self.dist_tracker.reset();
        }

        Ok(ControlFlow::Continue(()))
    }

    fn perturb(
        &mut self,
        target: &mut [i64],
        full_restart: bool,
        state: &PumpStageMut<'_>,
        clock: &mut clock::DetClock,
    ) {
        let mut perturb = round::PerturbContext {
            km: self.ctx.verify_ctx.km,
            trial_trail: state.trial_trail,
            cur_lp: state.cur_lp,
            active_mask: &self.active_mask,
            min_flips: super::PUMP_MIN_PERTURBATION_FLIPS,
            max_flips: super::PUMP_MAX_PERTURBATION_FLIPS,
            full_restart,
            target,
            rng: &mut self.rng,
        };
        round::perturb_cycling_target(&mut perturb, clock);
    }

    /// Projects the target back onto the LP polytope and tracks how far the new iterate is.
    fn project(
        &mut self,
        mut round: Round,
        proj_rem: Option<u64>,
        state: &mut PumpStageMut<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<StageFlow, heur::HeurError> {
        let proj_ctx = round::ProjectionStep {
            km: self.ctx.verify_ctx.km,
            st: self.ctx.st,
            target: &round.target,
            prev_lp: state.cur_lp,
            active_mask: &self.active_mask,
            alpha_ppm: self.alpha_ppm,
            obj_coeffs: self.ctx.obj_coeffs,
            obj_norm: self.ctx.obj_norm,
            pivots_cap: self.budget.pivots_cap,
        };
        let mut proj_frame = clock.push_frame_sub_ticks(proj_rem.unwrap_or(u64::MAX / 4));
        let proj_out = round::run_projection_step(
            state.lp_engine,
            proj_ctx,
            self.ctx.verify_ctx.cancel,
            proj_frame.clock_mut(),
        )?;
        let _ = proj_frame.finish();
        if proj_out.status == pump_lp::ProjectionStatus::Truncated {
            return Ok(ControlFlow::Break(StageEnd::TruncatedProjection));
        }

        let Some(next_lp) = proj_out.point else {
            if self.ctx.stopped(clock) {
                return Ok(FINISHED);
            }
            self.stall_rounds = self.stall_rounds.saturating_add(1);
            self.alpha_ppm = round::next_alpha_ppm(
                self.alpha_ppm,
                self.stall_rounds,
                super::PUMP_ALPHA_DECAY_PER_MILLE,
            );
            if self.is_stalled(state, clock) {
                return Ok(FINISHED);
            }
            self.perturb(&mut round.target, false, state, clock);
            return Ok(ControlFlow::Continue(()));
        };

        let dist = self.l1_distance(&next_lp, &round.target, clock);
        let (improved_best, next_alpha) = self.dist_tracker.observe(
            dist,
            self.alpha_ppm,
            &mut self.stall_rounds,
            state.best_cand.is_none(),
        );
        if improved_best {
            self.consecutive_cycles = 0;
            self.last_dist_improve_sub = clock.spent_sub_ticks();
        }
        self.alpha_ppm = next_alpha;
        *state.cur_lp = next_lp;

        Ok(if self.is_stalled(state, clock) {
            FINISHED
        } else {
            ControlFlow::Continue(())
        })
    }

    fn l1_distance(&self, lp: &[f64], target: &[i64], clock: &mut clock::DetClock) -> f64 {
        let dist: f64 = (0..self.ctx.verify_ctx.km.num_cols())
            .filter(|&c| self.active_mask.get(c).copied().unwrap_or(false))
            .map(|c| {
                let lv = lp.get(c).copied().unwrap_or(0.0);
                let tv = target.get(c).copied().unwrap_or(0) as f64;
                (lv - tv).abs()
            })
            .sum();
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(self.active_mask.len().div_ceil(8).max(1)).unwrap_or(1),
        );

        dist
    }

    /// Whether the pure distance objective went too many rounds and too much work without progress.
    fn is_stalled(&self, state: &PumpStageMut<'_>, clock: &clock::DetClock) -> bool {
        let total = self.budget.frame_total_budget;
        let (stall_work_budget, min_stall_rounds) =
            if self.binary_only || !self.ctx.has_general_ints {
                ((total / 2).max(1), super::PUMP_MIN_STALL_ROUNDS_BINARY)
            } else {
                (
                    (total.saturating_mul(2) / 3).max(1),
                    super::PUMP_MIN_STALL_ROUNDS_GENERAL,
                )
            };

        self.alpha_ppm == 0
            && self.stall_rounds >= min_stall_rounds
            && clock
                .spent_sub_ticks()
                .saturating_sub(self.last_dist_improve_sub)
                >= early_stall_budget(
                    stall_work_budget,
                    state.best_cand.is_none(),
                    self.dist_tracker.non_dec_rounds,
                    min_stall_rounds,
                )
    }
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
