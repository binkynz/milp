//! Single walk-pass driver loop and continuous LP skeleton completion helpers.

mod complete;
mod seed_scores;

use std::collections::BTreeSet;
use std::ops::ControlFlow;

use milp_core::clock;
use milp_model::kernel::{model, structure, trail};
use milp_model::policy;

use super::guard;
use super::rows;
use super::scoring;
use crate::{self as heur, adapter, adapter_budget, interval_sweep, row_eval, verify};

/// Walk work of one pass, split into moves and failed compound-escape searches.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct EscapeWork {
    /// Jumps, breakout bumps, violated-row escapes, and successful compound escapes.
    pub(super) moves: u64,
    /// Implied-guard escape searches that found no improving pair.
    pub(super) failed_guard: u64,
}

impl EscapeWork {
    /// A failed compound search is overhead; it may cost at most what the moves have.
    pub(super) const fn guard_affordable(self) -> bool {
        self.failed_guard <= self.moves
    }

    pub(super) const fn add_moves(&mut self, sub_ticks: u64) {
        self.moves = self.moves.saturating_add(sub_ticks);
    }

    pub(super) const fn add_failed_guard(&mut self, sub_ticks: u64) {
        self.failed_guard = self.failed_guard.saturating_add(sub_ticks);
    }
}

/// What a pass does after an LP completion of a zero-violation point fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FailedCompletion {
    /// Perturb out of the integer assignment and keep walking.
    Perturb,
    /// End the pass: the next pass of the schedule models the continuous columns more exactly.
    EndPass,
}

pub(super) struct WalkPassContext<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) active_slot: usize,
    pub(super) boxes: &'a [trail::ColBox],
    pub(super) obj_coeffs: &'a [i64],
    pub(super) cfg: super::WalkSatConfig,
    pub(super) row_mode: row_eval::RowFilterMode,
    pub(super) pass_cap_sub_ticks: u64,
    pub(super) has_completion_reserve: bool,
    pub(super) rng_salt: u64,
    pub(super) on_failed_completion: FailedCompletion,
}

#[derive(Clone, Copy)]
pub(super) struct InLoopCompletion<'a> {
    pub(super) lp_policy: &'a policy::LpBridgePolicy,
    pub(super) source: heur::CandidateSource,
    pub(super) rule: Option<heur::RuleFamily>,
    pub(super) active_slot: usize,
}

pub(super) enum WalkPassOutcome {
    Candidate(heur::PrimalCandidate),
    Skeleton(Vec<i64>),
    None,
}

/// How the loop of one walk pass ended.
enum PassEnd {
    /// The pass hands over this point.
    Point(WalkPassOutcome),
    /// The idle rule stopped it.
    Idle,
    /// Budget, cancellation, or no way on from a point whose completion failed.
    Stopped,
}

/// The pass ends when `Break`, else it takes another step.
type PassFlow = ControlFlow<PassEnd>;

/// What the idle rule measures. `best_viols` and `reference_penalty` only decrease, so it sees real
/// progress and every pass terminates.
struct Progress {
    idle: rows::IdleRule,
    best_viols: usize,
    reference_penalty: u128,
    step: u64,
    last_step: u64,
    completion_work: u64,
    last_completion_work: u64,
    loop_start_work: u64,
}

impl Progress {
    /// Checked before the zero-violation branch, so completion/perturbation cycles end too.
    fn is_idle(&self, elapsed: u64) -> bool {
        self.idle.is_idle(
            self.step,
            self.step.saturating_sub(self.last_step),
            self.completion_work
                .saturating_sub(self.last_completion_work),
            elapsed
                .saturating_sub(self.loop_start_work)
                .saturating_sub(self.completion_work),
        )
    }

    const fn mark(&mut self) {
        self.last_step = self.step;
        self.last_completion_work = self.completion_work;
    }
}

/// Integer assignments that the passes of one run have settled or set aside.
struct SkeletonMemo<'a> {
    tried: &'a mut BTreeSet<u64>,
    deferred_hashes: &'a mut BTreeSet<u64>,
    deferred: &'a mut Vec<(u64, Vec<i64>)>,
}

/// One running walk pass.
struct WalkPass<'a> {
    ctx: &'a WalkPassContext<'a>,
    completion: Option<InLoopCompletion<'a>>,
    cancel: Option<&'a clock::CancelToken>,
    memo: SkeletonMemo<'a>,
    state: super::WalkSatState<'a>,
    rng: clock::DeterministicRng,
    progress: Progress,
    escape_work: EscapeWork,
    mixed_int_cols: Option<Vec<usize>>,
}

/// Guard graph of the pass: the one the run keeps in `slot`, built on first use. A graph cut short
/// by the frame goes to `local` and serves this pass only.
fn pass_guard<'g>(
    ctx: &WalkPassContext<'_>,
    scores: &rows::JumpScores,
    slot: &'g mut Option<guard::GuardGraph>,
    local: &'g mut Option<guard::GuardGraph>,
    frame: &mut clock::ClockFrame<'_>,
) -> &'g guard::GuardGraph {
    if slot.is_none() {
        let built = guard::build_guard_graph_and_prios(ctx.km, ctx.st, scores, frame);
        if frame.is_expired() {
            return local.insert(built);
        }
        *slot = Some(built);
    }

    slot.get_or_insert_with(|| guard::GuardGraph::empty(ctx.km.num_cols()))
}

/// Runs one walk pass from `seed_vals` in a frame of `ctx.pass_cap_sub_ticks`.
///
/// A pass the frame or cancellation ended is not [`clock::Budgeted::Complete`], and its partial
/// result, if any, is a point worth completing. LP completions that hit their own cap leave their
/// skeleton in `memo.deferred_skeletons`, never in `memo.tried_int_hashes`.
pub(super) fn run_walk_sat_pass_with_completion(
    ctx: &WalkPassContext<'_>,
    seed_vals: Vec<i64>,
    in_loop_completion: Option<InLoopCompletion<'_>>,
    memo: &mut guard::RunMemo,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<clock::Budgeted<WalkPassOutcome>, heur::HeurError> {
    let km = ctx.km;
    let mut frame = clock.push_frame_sub_ticks(ctx.pass_cap_sub_ticks.max(1));
    let Some(inc) =
        row_eval::IncrementalRows::from_model_with_mode(km, &seed_vals, ctx.row_mode, &mut frame)
    else {
        return Ok(adapter_budget::cut_short(cancel, None));
    };
    if ctx.row_mode == row_eval::RowFilterMode::PureIntegerRows && !inc.has_active_constraints() {
        return Ok(clock::Budgeted::Complete(WalkPassOutcome::None));
    }

    let penalty = start_penalty(ctx, &seed_vals, &inc, cancel, &mut frame);
    let guard::RunMemo {
        tried_int_hashes,
        deferred_int_hashes,
        deferred_skeletons,
        guards: [int_guard, all_guard],
    } = memo;
    let guard_slot = if ctx.row_mode == row_eval::RowFilterMode::AllColumns {
        all_guard
    } else {
        int_guard
    };
    let mut local_guard = None;
    let guard = pass_guard(
        ctx,
        &penalty.scores,
        guard_slot,
        &mut local_guard,
        &mut frame,
    );
    let state = start_state(ctx, guard, seed_vals, inc, penalty);
    let memo = SkeletonMemo {
        tried: tried_int_hashes,
        deferred_hashes: deferred_int_hashes,
        deferred: deferred_skeletons,
    };
    let (mut pass, start_point) =
        WalkPass::new(ctx, in_loop_completion, cancel, memo, state, &mut frame);
    let end = match start_point {
        Some(vals) => PassEnd::Point(WalkPassOutcome::Skeleton(vals)),
        None => pass.walk(&mut frame)?,
    };
    if let Some(outcome) = pass.settled_outcome(end, &mut frame) {
        let interrupted = frame.is_expired() || clock::CancelToken::any_cancelled(cancel);
        let _ = frame.finish();
        return Ok(end_pass(outcome, interrupted, cancel));
    }

    pass.sweep_last_point(&mut frame);
    let search_expired = frame.is_expired();
    let _ = frame.finish();
    let outcome = pass.last_point_outcome(search_expired, clock);
    // The row scan above reads an expired clock as unsatisfied.
    let interrupted =
        search_expired || clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel);

    Ok(end_pass(outcome, interrupted, cancel))
}

/// Unit row weights, the cutoff row, and the jump score of every movable column.
fn start_penalty(
    ctx: &WalkPassContext<'_>,
    seed_vals: &[i64],
    inc: &row_eval::IncrementalRows,
    cancel: Option<&clock::CancelToken>,
    frame: &mut clock::ClockFrame<'_>,
) -> super::WalkPenalty {
    let km = ctx.km;
    let lin_weights = vec![1_u64; km.num_linear()];
    let cutoff = match ctx.cfg.mode {
        super::WalkSatMode::Feasibility => None,
        super::WalkSatMode::Cutoff { target_objective } => Some(rows::CutoffRow::new(
            target_objective,
            ctx.obj_coeffs,
            seed_vals,
        )),
    };
    let allow_continuous = ctx.row_mode == row_eval::RowFilterMode::AllColumns;
    let mut scores = rows::JumpScores::new(km, ctx.boxes, allow_continuous, frame);
    let seed_view = seed_scores::SeedScoresView {
        km,
        active_slot: ctx.active_slot,
        boxes: ctx.boxes,
        obj_coeffs: ctx.obj_coeffs,
        seed_vals,
        lin_weights: &lin_weights,
        cutoff,
    };
    seed_scores::seed_jump_scores(&seed_view, inc, &mut scores, cancel, frame);

    super::WalkPenalty {
        lin_weights,
        cutoff,
        scores,
    }
}

fn start_state<'a>(
    ctx: &WalkPassContext<'a>,
    guard: &'a guard::GuardGraph,
    vals: Vec<i64>,
    inc: row_eval::IncrementalRows,
    penalty: super::WalkPenalty,
) -> super::WalkSatState<'a> {
    let ncols = ctx.km.num_cols();
    super::WalkSatState {
        prob: super::WalkProblem {
            km: ctx.km,
            active_slot: ctx.active_slot,
            boxes: ctx.boxes,
            obj_coeffs: ctx.obj_coeffs,
            guard,
        },
        vals,
        inc,
        penalty,
        scratch: super::WalkScratch {
            eq_zeros: None,
            hub_cover: rows::HubCover::new(ncols),
            visited: rows::StampSet::new(ncols),
            skipped_ind_card: Vec::new(),
            skipped_cut: Vec::new(),
            ind_card_neighbors: Vec::new(),
        },
    }
}

impl<'a> WalkPass<'a> {
    /// Sets up the loop. Without in-loop completion a start that violates nothing needs no walk
    /// and comes back polished.
    fn new(
        ctx: &'a WalkPassContext<'a>,
        completion: Option<InLoopCompletion<'a>>,
        cancel: Option<&'a clock::CancelToken>,
        memo: SkeletonMemo<'a>,
        mut state: super::WalkSatState<'a>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> (Self, Option<Vec<i64>>) {
        let km = ctx.km;
        let ncols = km.num_cols();
        let rng = clock::DeterministicRng::new(
            0x5761_6c6b_5341_5401_u64 ^ ctx.rng_salt ^ u64::try_from(ncols).unwrap_or(0),
            0,
            0,
            frame.clock_mut().worker(),
        );
        // Dense pass-local setup: linear weight table, cutoff activity, two stamp sets, and the
        // two hub cover tables.
        scoring::charge_dense_scan(
            frame,
            km.num_linear().saturating_add(ncols.saturating_mul(4)),
        );
        let start_point = (completion.is_none() && state.total_violated() == 0)
            .then(|| state.polished_feasible_copy(usize::MAX, cancel, frame));

        // Rows the pass walks on: linear, indicator, cardinality, and the objective cutoff.
        let walk_rows = km
            .num_linear()
            .saturating_add(km.indicators().len())
            .saturating_add(km.cardinalities().len())
            .saturating_add(usize::from(state.penalty.cutoff.is_some()));
        let progress = Progress {
            idle: rows::IdleRule::new(state.penalty.scores.movable_count, walk_rows),
            best_viols: state.total_violated(),
            reference_penalty: state.weighted_penalty(frame),
            step: 0,
            last_step: 0,
            completion_work: 0,
            last_completion_work: 0,
            loop_start_work: frame.elapsed_sub_ticks(),
        };
        let pass = Self {
            ctx,
            completion,
            cancel,
            memo,
            state,
            rng,
            progress,
            escape_work: EscapeWork::default(),
            mixed_int_cols: None,
        };

        (pass, start_point)
    }

    fn walk(&mut self, frame: &mut clock::ClockFrame<'_>) -> Result<PassEnd, heur::HeurError> {
        loop {
            if let ControlFlow::Break(end) = self.step(frame)? {
                return Ok(end);
            }
        }
    }

    fn step(&mut self, frame: &mut clock::ClockFrame<'_>) -> Result<PassFlow, heur::HeurError> {
        if self.progress.is_idle(frame.elapsed_sub_ticks()) {
            return Ok(ControlFlow::Break(PassEnd::Idle));
        }
        self.progress.step = self.progress.step.saturating_add(1);
        let cur_viols = self.state.total_violated();
        if cur_viols == 0 {
            if self.progress.best_viols > 0 {
                self.progress.best_viols = 0;
                self.progress.reference_penalty = 0;
                self.progress.mark();
            }
            let Some(completion) = self.completion else {
                // Every row (and the objective cutoff, if any) holds: no column has a positive
                // jump score, so further iterations cannot move. Polish and stop in both modes.
                let point = self
                    .state
                    .polished_feasible_copy(usize::MAX, self.cancel, frame);
                return Ok(ControlFlow::Break(PassEnd::Point(
                    WalkPassOutcome::Skeleton(point),
                )));
            };
            if self.holds_after_polish(frame) {
                return self.complete_or_leave(completion, frame);
            }
        }
        if frame.is_expired() || clock::CancelToken::any_cancelled(self.cancel) {
            return Ok(ControlFlow::Break(PassEnd::Stopped));
        }

        if cur_viols < self.progress.best_viols {
            self.progress.best_viols = cur_viols;
            self.progress.mark();
        } else if self.progress.step.is_multiple_of(64) {
            let new_p = self.state.weighted_penalty(frame);
            if new_p.saturating_mul(10) <= self.progress.reference_penalty.saturating_mul(9) {
                self.progress.reference_penalty = new_p;
                self.progress.mark();
            }
        }
        self.move_once(frame);

        Ok(ControlFlow::Continue(()))
    }

    /// Takes the best sampled jump, else escapes the local minimum.
    fn move_once(&mut self, frame: &mut clock::ClockFrame<'_>) {
        let before = frame.elapsed_sub_ticks();
        if let Some(chosen) = self.state.sample_good_column(&mut self.rng) {
            let _ = self.state.apply_jump_move(chosen, frame);
            self.escape_work
                .add_moves(frame.elapsed_sub_ticks().saturating_sub(before));
            return;
        }

        // Local minimum: try an improving implied-guard pair while failed searches for one
        // have cost no more than the moves; otherwise bump the breakout weights and move the
        // best column of a random violated row.
        if self.escape_work.guard_affordable() {
            let moved = self.state.try_implied_guard_escape(&mut self.rng, frame);
            let spent = frame.elapsed_sub_ticks().saturating_sub(before);
            if moved {
                self.escape_work.add_moves(spent);
                return;
            }
            self.escape_work.add_failed_guard(spent);
        }
        let before = frame.elapsed_sub_ticks();
        self.state.bump_violated_weights(frame);
        let _ = self.state.escape_broken_row(&mut self.rng, frame);
        self.escape_work
            .add_moves(frame.elapsed_sub_ticks().saturating_sub(before));
    }

    /// Polishes a zero-violation point and checks that its pure-integer rows all hold.
    fn holds_after_polish(&mut self, frame: &mut clock::ClockFrame<'_>) -> bool {
        if matches!(self.ctx.cfg.mode, super::WalkSatMode::Feasibility) {
            self.state.polish_feasible_objective(self.cancel, frame);
        }

        self.state.total_violated() == 0
            && verify::pure_integer_rows_satisfied(self.ctx.km, &self.state.vals, frame.clock_mut())
    }

    /// Completes the integer assignment unless the run knows it, then perturbs out of it.
    fn complete_or_leave(
        &mut self,
        completion: InLoopCompletion<'_>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<PassFlow, heur::HeurError> {
        let km = self.ctx.km;
        scoring::charge_dense_scan(frame, km.num_cols());
        let skel_hash = verify::check::hash_int_columns(km, &self.state.vals);
        if !self.memo.tried.contains(&skel_hash) && !self.memo.deferred_hashes.contains(&skel_hash)
        {
            if frame.is_expired() {
                return Ok(ControlFlow::Break(PassEnd::Stopped));
            }
            if let Some(point) = self.complete_in_loop(completion, skel_hash, frame)? {
                return Ok(ControlFlow::Break(PassEnd::Point(point)));
            }
        }

        let left = self.ctx.on_failed_completion == FailedCompletion::Perturb
            && self.state.perturb_out_of_int_assignment(
                &mut self.mixed_int_cols,
                &mut self.rng,
                frame,
            );
        Ok(if left {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(PassEnd::Stopped)
        })
    }

    /// Runs the capped LP completion of the current point. Returns the certified candidate, or the
    /// point itself when the frame ran out under the LP and a reserve is left to finish it.
    fn complete_in_loop(
        &mut self,
        completion: InLoopCompletion<'_>,
        skel_hash: u64,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<Option<WalkPassOutcome>, heur::HeurError> {
        let km = self.ctx.km;
        let skel_sub = walk_sat_completion_cap_sub(
            km.total_nnz(),
            km.num_cols(),
            completion.lp_policy.node_work_cap.sub_ticks(),
            self.ctx.cfg.lp_cost_hint_sub_ticks,
        );
        let target = verify::completion_stage::CompletionTarget::new(
            completion.source,
            completion.rule,
            false,
            completion.active_slot,
        )
        .with_work_cap_sub_ticks(Some(skel_sub));
        let mut cframe = frame.push_frame_sub_ticks(skel_sub);
        let lp_res = verify_then_complete_outcome(
            km,
            &self.state.vals,
            completion.lp_policy,
            target,
            self.cancel,
            cframe.clock_mut(),
        );
        let cframe_expired = cframe.is_expired();
        let cframe_cancelled = clock::CancelToken::any_cancelled(self.cancel);
        self.progress.completion_work = self
            .progress
            .completion_work
            .saturating_add(cframe.finish());

        match lp_res? {
            verify::CompletionOutcome::Candidate(cand) => {
                return Ok(Some(WalkPassOutcome::Candidate(cand)));
            }
            verify::CompletionOutcome::Infeasible if !cframe_expired && !cframe_cancelled => {
                self.memo.tried.insert(skel_hash);
            }
            verify::CompletionOutcome::Infeasible | verify::CompletionOutcome::Undecided => {
                guard::record_deferred(
                    self.memo.deferred_hashes,
                    self.memo.deferred,
                    skel_hash,
                    self.state.vals.clone(),
                );
                if frame.is_expired() && cframe_expired && self.ctx.has_completion_reserve {
                    let vals = std::mem::take(&mut self.state.vals);
                    return Ok(Some(WalkPassOutcome::Skeleton(vals)));
                }
            }
        }

        Ok(None)
    }

    /// The outcome of a pass that needs no further look at its last point, else `None`.
    fn settled_outcome(
        &self,
        end: PassEnd,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<WalkPassOutcome> {
        if let PassEnd::Point(outcome) = end {
            return Some(outcome);
        }
        if self.state.total_violated() > 0 {
            return None;
        }
        if self.completion.is_none() {
            scoring::charge_dense_scan(frame, self.ctx.km.num_cols());
            return Some(WalkPassOutcome::Skeleton(self.state.vals.clone()));
        }

        // An idle pass at zero violations would have completed in the loop had it not stalled.
        matches!(end, PassEnd::Idle).then_some(WalkPassOutcome::None)
    }

    fn sweep_last_point(&mut self, frame: &mut clock::ClockFrame<'_>) {
        if !frame.is_expired() && self.state.inc.mode() != row_eval::RowFilterMode::PureIntegerRows
        {
            let _ = interval_sweep::sweep_in_place(
                self.ctx.km,
                self.ctx.boxes,
                &mut self.state.vals,
                &mut self.state.inc,
                self.ctx.obj_coeffs,
                1,
                frame,
            );
        }
    }

    /// Hands over the swept last point when its integer rows hold and a completion can still run.
    fn last_point_outcome(
        self,
        search_expired: bool,
        clock: &mut clock::DetClock,
    ) -> WalkPassOutcome {
        let km = self.ctx.km;
        let vals = self.state.vals;
        let cutoff_violated = self
            .state
            .penalty
            .cutoff
            .is_some_and(rows::CutoffRow::is_violated);
        let all_sat = self.state.inc.total_violated() == 0 && !cutoff_violated;
        let can_complete =
            !search_expired || (self.ctx.has_completion_reserve && !clock.is_frame_expired());
        let mixed = verify::has_continuous_columns(km);
        // Certifying a pure-integer point starts no LP, so it needs no budget after the search.
        let worth_completing = (all_sat && (!mixed || can_complete))
            || (can_complete
                && mixed
                && !cutoff_violated
                && verify::pure_integer_rows_satisfied(km, &vals, clock));
        if !worth_completing {
            return WalkPassOutcome::None;
        }
        if self.completion.is_some() {
            clock.record_scan(km.num_cols().div_ceil(8).max(1));
            if self
                .memo
                .tried
                .contains(&verify::check::hash_int_columns(km, &vals))
            {
                return WalkPassOutcome::None;
            }
        }

        WalkPassOutcome::Skeleton(vals)
    }
}

/// Tags how a pass ended; an interrupted one keeps the point it holds.
fn end_pass(
    outcome: WalkPassOutcome,
    interrupted: bool,
    cancel: Option<&clock::CancelToken>,
) -> clock::Budgeted<WalkPassOutcome> {
    if !interrupted {
        return clock::Budgeted::Complete(outcome);
    }
    let partial = match outcome {
        WalkPassOutcome::None => None,
        found => Some(found),
    };
    adapter_budget::cut_short(cancel, partial)
}

pub(super) fn verify_then_complete_outcome(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    target: verify::completion_stage::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::CompletionOutcome, heur::HeurError> {
    complete::verify_then_complete_outcome(km, vals, lp_policy, target, cancel, clock)
}

pub(super) fn complete_walk_skeleton_outcome(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    target: verify::completion_stage::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<(verify::completion_stage::RuleOutcome, bool), heur::HeurError> {
    complete::complete_walk_skeleton_outcome(km, vals, lp_policy, target, cancel, clock)
}

pub(super) fn record_skeleton_outcome(
    km: &model::Model,
    vals: Vec<i64>,
    target: verify::completion_stage::CompletionTarget,
    res: (verify::completion_stage::RuleOutcome, bool),
    memo: &mut guard::RunMemo,
    pending_skeletons: &mut Vec<verify::PendingSkeleton>,
    clock: &mut clock::DetClock,
) -> Option<heur::PrimalCandidate> {
    complete::record_skeleton_outcome(km, vals, target, res, memo, pending_skeletons, clock)
}

pub(super) fn walk_sat_completion_cap_sub(
    nnz: usize,
    ncols: usize,
    policy_cap_sub: u64,
    lp_cost_hint_sub_ticks: Option<u64>,
) -> u64 {
    adapter::context::inline_completion_cap_sub(nnz, ncols, policy_cap_sub, lp_cost_hint_sub_ticks)
}

pub(super) fn remaining_search_budget(
    search_cap_sub_ticks: Option<u64>,
    frame_start: u64,
    clock: &clock::DetClock,
) -> Option<u64> {
    search_cap_sub_ticks
        .map(|cap| cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start)))
}
