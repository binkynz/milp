//! Single walk-pass driver loop and continuous LP skeleton completion helpers.

use milp_core::clock;
use milp_model::kernel::{model, structure, trail};
use milp_model::policy;

use super::guard;
use super::rows;
use super::scoring;
use crate::{self as heur, adapter, interval_sweep, row_eval, verify};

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

pub(super) fn run_walk_sat_pass_with_completion(
    ctx: &WalkPassContext<'_>,
    seed_vals: Vec<i64>,
    in_loop_completion: Option<InLoopCompletion<'_>>,
    memo: &mut guard::RunMemo,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<WalkPassOutcome, heur::HeurError> {
    let km = ctx.km;
    let ncols = km.num_cols();
    let mut frame = clock.push_frame_sub_ticks(ctx.pass_cap_sub_ticks.max(1));
    let Some(inc) =
        row_eval::IncrementalRows::from_model_with_mode(km, &seed_vals, ctx.row_mode, &mut frame)
    else {
        let _ = frame.finish();
        return Ok(WalkPassOutcome::None);
    };
    if ctx.row_mode == row_eval::RowFilterMode::PureIntegerRows && !inc.has_active_constraints() {
        let _ = frame.finish();
        return Ok(WalkPassOutcome::None);
    }

    let lin_weights = vec![1_u64; km.num_linear()];
    let cutoff = match ctx.cfg.mode {
        super::WalkSatMode::Feasibility => None,
        super::WalkSatMode::Cutoff { target_objective } => Some(rows::CutoffRow::new(
            target_objective,
            ctx.obj_coeffs,
            &seed_vals,
        )),
    };

    let allow_continuous = ctx.row_mode == row_eval::RowFilterMode::AllColumns;
    let mut scores = rows::JumpScores::new(km, ctx.boxes, allow_continuous, &mut frame);
    let init_view = rows::ScoreView {
        km,
        inc: &inc,
        lin_weights: &lin_weights,
        obj_coeffs: ctx.obj_coeffs,
        cutoff,
    };
    // Every movable column needs a landing: incremental score updates skip columns without
    // one, so a column first relanded only when its rows break would never re-enter the pool.
    // Columns of violated rows go first, as they hold every initially positive score.
    let mut seed_visited = rows::StampSet::new(ncols);
    seed_visited.reset();
    let mut seed_work = 0_u64;
    let seed_col = |c: usize,
                    scores: &mut rows::JumpScores,
                    seed_visited: &mut rows::StampSet,
                    seed_work: &mut u64,
                    f: &mut clock::ClockFrame<'_>| {
        if f.is_expired() {
            return;
        }
        if scores.is_movable(c)
            && seed_visited.insert(c)
            && let Some(cbox) = ctx.boxes.get(c)
        {
            let cur_v = seed_vals.get(c).copied().unwrap_or(0);
            *seed_work = seed_work.saturating_add(scores.reland(&init_view, c, cur_v, cbox));
            if *seed_work >= 64 {
                f.record(clock::CounterFamily::Polish, *seed_work);
                *seed_work = 0;
            }
        }
    };
    for &r in inc.violated_linear_rows() {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        for term in km.linear_terms(r) {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            seed_col(
                term.column.slot(),
                &mut scores,
                &mut seed_visited,
                &mut seed_work,
                &mut frame,
            );
        }
    }
    for &ind_slot in inc.violated_indicator_rows() {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        if let Some(ind) = km.indicators().get(ind_slot) {
            seed_col(
                ind.literal.slot(),
                &mut scores,
                &mut seed_visited,
                &mut seed_work,
                &mut frame,
            );
        }
        for term in km.indicator_terms(ind_slot) {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            seed_col(
                term.column.slot(),
                &mut scores,
                &mut seed_visited,
                &mut seed_work,
                &mut frame,
            );
        }
    }
    for &card_slot in inc.violated_cardinality_rows() {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        for cid in km.cardinality_columns(card_slot) {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            seed_col(
                cid.slot(),
                &mut scores,
                &mut seed_visited,
                &mut seed_work,
                &mut frame,
            );
        }
    }
    if cutoff.is_some_and(rows::CutoffRow::is_violated) {
        for t in km.level_terms(ctx.active_slot) {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            seed_col(
                t.column.slot(),
                &mut scores,
                &mut seed_visited,
                &mut seed_work,
                &mut frame,
            );
        }
    }
    scoring::charge_dense_scan(&mut frame, ncols);
    for c in 0..ncols {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        seed_col(
            c,
            &mut scores,
            &mut seed_visited,
            &mut seed_work,
            &mut frame,
        );
    }
    if seed_work > 0 {
        frame.record(clock::CounterFamily::Polish, seed_work);
    }

    let mask = usize::from(allow_continuous);
    let mut local_guard = None;
    if memo.guards.get(mask).is_none_or(Option::is_none) {
        let built = guard::build_guard_graph_and_prios(km, ctx.st, &scores, &mut frame);
        // A graph cut short by the frame serves this pass only.
        if frame.is_expired() {
            local_guard = Some(built);
        } else if let Some(slot) = memo.guards.get_mut(mask) {
            *slot = Some(built);
        }
    }
    let empty_guard;
    let guard = match (&local_guard, memo.guards.get(mask)) {
        (Some(g), _) | (None, Some(Some(g))) => g,
        _ => {
            empty_guard = guard::GuardGraph::empty(ncols);
            &empty_guard
        }
    };

    let mut state = super::WalkSatState {
        prob: super::WalkProblem {
            km,
            active_slot: ctx.active_slot,
            boxes: ctx.boxes,
            obj_coeffs: ctx.obj_coeffs,
            guard,
        },
        vals: seed_vals,
        inc,
        penalty: super::WalkPenalty {
            lin_weights,
            cutoff,
            scores,
        },
        scratch: super::WalkScratch {
            eq_zeros: None,
            hub_cover: rows::HubCover::new(ncols),
            visited: rows::StampSet::new(ncols),
            skipped_ind_card: Vec::new(),
            skipped_cut: Vec::new(),
            ind_card_neighbors: Vec::new(),
        },
    };

    let mut rng = clock::DeterministicRng::new(
        0x5761_6c6b_5341_5401_u64 ^ ctx.rng_salt ^ u64::try_from(ncols).unwrap_or(0),
        0,
        0,
        frame.clock_mut().worker(),
    );

    // Dense pass-local setup: linear weight table, cutoff activity, two stamp sets, and the
    // two hub cover tables.
    scoring::charge_dense_scan(
        &mut frame,
        km.num_linear().saturating_add(ncols.saturating_mul(4)),
    );

    let mut best_feasible: Option<Vec<i64>> = None;
    if in_loop_completion.is_none() && state.total_violated() == 0 {
        best_feasible = Some(state.polished_feasible_copy(usize::MAX, cancel, &mut frame));
    }

    let mut mixed_int_cols_cache: Option<Vec<usize>> = None;
    // `pass_best_viols` and `reference_penalty` only decrease, so the idle rule measures real
    // progress and every pass terminates.
    let mut pass_best_viols = state.total_violated();
    let mut reference_penalty = state.weighted_penalty(&mut frame);
    // Rows the pass walks on: linear, indicator, cardinality, and the objective cutoff.
    let walk_rows = km
        .num_linear()
        .saturating_add(km.indicators().len())
        .saturating_add(km.cardinalities().len())
        .saturating_add(usize::from(state.penalty.cutoff.is_some()));
    let idle = rows::IdleRule::new(state.penalty.scores.movable_count, walk_rows);
    let mut step = 0_u64;
    let mut completion_work = 0_u64;
    let mut last_progress_step = 0_u64;
    let loop_start_work = frame.elapsed_sub_ticks();
    let mut last_progress_completion = 0_u64;
    let mut escape_work = EscapeWork::default();
    let mut ended_idle = false;

    loop {
        if best_feasible.is_some() {
            break;
        }
        // Checked before the zero-violation branch, so completion/perturbation cycles end too.
        let elapsed_now = frame.elapsed_sub_ticks();
        if idle.is_idle(
            step,
            step.saturating_sub(last_progress_step),
            completion_work.saturating_sub(last_progress_completion),
            elapsed_now
                .saturating_sub(loop_start_work)
                .saturating_sub(completion_work),
        ) {
            ended_idle = true;
            break;
        }
        step = step.saturating_add(1);
        let cur_viols = state.total_violated();
        if cur_viols == 0 {
            if pass_best_viols > 0 {
                pass_best_viols = 0;
                reference_penalty = 0;
                last_progress_step = step;
                last_progress_completion = completion_work;
            }
            if let Some(comp) = in_loop_completion {
                if matches!(ctx.cfg.mode, super::WalkSatMode::Feasibility) {
                    state.polish_feasible_objective(cancel, &mut frame);
                }
                if state.total_violated() == 0
                    && verify::pure_integer_rows_satisfied(km, &state.vals, frame.clock_mut())
                {
                    scoring::charge_dense_scan(&mut frame, ncols);
                    let skel_hash = verify::check::hash_int_columns(km, &state.vals);
                    if !memo.tried_int_hashes.contains(&skel_hash)
                        && !memo.deferred_int_hashes.contains(&skel_hash)
                    {
                        if frame.is_expired() {
                            break;
                        }
                        let skel_sub = walk_sat_completion_cap_sub(
                            km.total_nnz(),
                            ncols,
                            comp.lp_policy.node_work_cap.sub_ticks(),
                            ctx.cfg.lp_cost_hint_sub_ticks,
                        );
                        let target = verify::completion_stage::CompletionTarget::new(
                            comp.source,
                            comp.rule,
                            false,
                            comp.active_slot,
                        )
                        .with_work_cap_sub_ticks(Some(skel_sub));
                        let mut cframe = frame.push_frame_sub_ticks(skel_sub);
                        let lp_res = verify_then_complete_outcome(
                            km,
                            &state.vals,
                            comp.lp_policy,
                            target,
                            cancel,
                            cframe.clock_mut(),
                        );
                        let cframe_expired = cframe.is_expired();
                        let cframe_cancelled = clock::CancelToken::any_cancelled(cancel);
                        completion_work = completion_work.saturating_add(cframe.finish());
                        match lp_res? {
                            verify::CompletionOutcome::Candidate(cand) => {
                                let _ = frame.finish();
                                return Ok(WalkPassOutcome::Candidate(cand));
                            }
                            verify::CompletionOutcome::Infeasible
                                if !cframe_expired && !cframe_cancelled =>
                            {
                                memo.tried_int_hashes.insert(skel_hash);
                            }
                            verify::CompletionOutcome::Infeasible
                            | verify::CompletionOutcome::Undecided => {
                                guard::record_deferred(
                                    &mut memo.deferred_int_hashes,
                                    &mut memo.deferred_skeletons,
                                    skel_hash,
                                    state.vals.clone(),
                                );
                                if frame.is_expired()
                                    && cframe_expired
                                    && ctx.has_completion_reserve
                                {
                                    let _ = frame.finish();
                                    return Ok(WalkPassOutcome::Skeleton(state.vals));
                                }
                            }
                        }
                    }
                    if ctx.on_failed_completion == FailedCompletion::EndPass
                        || !state.perturb_out_of_int_assignment(
                            &mut mixed_int_cols_cache,
                            &mut rng,
                            &mut frame,
                        )
                    {
                        break;
                    }
                    continue;
                }
            } else {
                // Every row (and the objective cutoff, if any) holds: no column has a positive
                // jump score, so further iterations cannot move. Polish and stop in both modes.
                best_feasible = Some(state.polished_feasible_copy(usize::MAX, cancel, &mut frame));
                break;
            }
        }
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        if cur_viols < pass_best_viols {
            pass_best_viols = cur_viols;
            last_progress_step = step;
            last_progress_completion = completion_work;
        } else if step.is_multiple_of(64) {
            let new_p = state.weighted_penalty(&mut frame);
            if new_p.saturating_mul(10) <= reference_penalty.saturating_mul(9) {
                reference_penalty = new_p;
                last_progress_step = step;
                last_progress_completion = completion_work;
            }
        }
        let before = frame.elapsed_sub_ticks();
        if let Some(chosen) = state.sample_good_column(&mut rng) {
            let _ = state.apply_jump_move(chosen, &mut frame);
            escape_work.add_moves(frame.elapsed_sub_ticks().saturating_sub(before));
            continue;
        }

        // Local minimum: try an improving implied-guard pair while failed searches for one
        // have cost no more than the moves; otherwise bump the breakout weights and move the
        // best column of a random violated row.
        if escape_work.guard_affordable() {
            let moved = state.try_implied_guard_escape(&mut rng, &mut frame);
            let spent = frame.elapsed_sub_ticks().saturating_sub(before);
            if moved {
                escape_work.add_moves(spent);
                continue;
            }
            escape_work.add_failed_guard(spent);
        }
        let before = frame.elapsed_sub_ticks();
        state.bump_violated_weights(&mut frame);
        let _ = state.escape_broken_row(&mut rng, &mut frame);
        escape_work.add_moves(frame.elapsed_sub_ticks().saturating_sub(before));
    }

    if in_loop_completion.is_none() {
        if state.total_violated() == 0 && best_feasible.is_none() {
            scoring::charge_dense_scan(&mut frame, ncols);
            best_feasible = Some(state.vals.clone());
        }
        if let Some(feasible) = best_feasible {
            let _ = frame.finish();
            return Ok(WalkPassOutcome::Skeleton(feasible));
        }
    }

    // An idle pass at zero violations would have completed in the loop had it not stalled.
    if ended_idle && state.total_violated() == 0 {
        let _ = frame.finish();
        return Ok(WalkPassOutcome::None);
    }
    let mut fallback = state.vals;
    if !frame.is_expired() && state.inc.mode() != row_eval::RowFilterMode::PureIntegerRows {
        let _ = interval_sweep::sweep_in_place(
            km,
            ctx.boxes,
            &mut fallback,
            &mut state.inc,
            ctx.obj_coeffs,
            1,
            &mut frame,
        );
    }
    let search_expired = frame.is_expired();
    let _ = frame.finish();
    let cutoff_violated = state
        .penalty
        .cutoff
        .is_some_and(rows::CutoffRow::is_violated);
    let all_sat = state.inc.total_violated() == 0 && !cutoff_violated;
    let can_complete_after_search = ctx.has_completion_reserve && !clock.is_frame_expired();
    let ready_continuous = (!search_expired || can_complete_after_search)
        && verify::has_continuous_columns(km)
        && !cutoff_violated;
    if (all_sat && (!search_expired || can_complete_after_search))
        || (ready_continuous && verify::pure_integer_rows_satisfied(km, &fallback, clock))
    {
        let already_tried = if in_loop_completion.is_some() {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(ncols.div_ceil(8).max(1)).unwrap_or(u64::MAX),
            );
            memo.tried_int_hashes
                .contains(&verify::check::hash_int_columns(km, &fallback))
        } else {
            false
        };
        if already_tried {
            Ok(WalkPassOutcome::None)
        } else {
            Ok(WalkPassOutcome::Skeleton(fallback))
        }
    } else {
        Ok(WalkPassOutcome::None)
    }
}

/// Certifies the full walk point first; the LP completion then only improves the objective,
/// so a capped completion cannot discard a feasible point.
pub(super) fn verify_then_complete_outcome(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    target: verify::completion_stage::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::CompletionOutcome, heur::HeurError> {
    let direct = verify::check::verify_full_i64_point_at(km, vals, target, clock)?;
    if let Some(d) = direct.as_ref()
        && clock.is_frame_expired()
    {
        return Ok(verify::CompletionOutcome::Candidate(d.clone()));
    }
    let completed =
        verify::complete_and_verify_outcome(km, vals, lp_policy, target, cancel, clock)?;

    Ok(match (direct, completed) {
        (Some(d), verify::CompletionOutcome::Candidate(c)) => {
            verify::CompletionOutcome::Candidate(if c.objective < d.objective { c } else { d })
        }
        (Some(d), verify::CompletionOutcome::Infeasible | verify::CompletionOutcome::Undecided) => {
            verify::CompletionOutcome::Candidate(d)
        }
        (None, outcome) => outcome,
    })
}

/// Completes or defers a walk skeleton (see [`verify_then_complete_outcome`]).
pub(super) fn complete_walk_skeleton_outcome(
    km: &model::Model,
    vals: &[i64],
    lp_policy: &policy::LpBridgePolicy,
    target: verify::completion_stage::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<(verify::completion_stage::RuleOutcome, bool), heur::HeurError> {
    if !verify::has_continuous_columns(km) {
        return Ok((
            verify::completion_stage::skeleton::complete_or_defer_i64(
                km, vals, lp_policy, target, cancel, clock,
            )?,
            false,
        ));
    }
    if target.defer_completion {
        if let Some(direct) = verify::check::verify_full_i64_point_at(km, vals, target, clock)? {
            return Ok((
                verify::completion_stage::RuleOutcome::Candidate(direct),
                false,
            ));
        }
        return Ok((
            verify::completion_stage::skeleton::complete_or_defer_i64(
                km, vals, lp_policy, target, cancel, clock,
            )?,
            false,
        ));
    }

    Ok(
        match verify_then_complete_outcome(km, vals, lp_policy, target, cancel, clock)? {
            verify::CompletionOutcome::Candidate(cand) => (
                verify::completion_stage::RuleOutcome::Candidate(cand),
                false,
            ),
            verify::CompletionOutcome::Infeasible => {
                (verify::completion_stage::RuleOutcome::None, false)
            }
            verify::CompletionOutcome::Undecided => {
                (verify::completion_stage::RuleOutcome::None, true)
            }
        },
    )
}

pub(super) fn record_skeleton_outcome(
    km: &model::Model,
    vals: Vec<i64>,
    target: verify::completion_stage::CompletionTarget,
    (out, undecided): (verify::completion_stage::RuleOutcome, bool),
    memo: &mut guard::RunMemo,
    pending_skeletons: &mut Vec<verify::PendingSkeleton>,
    clock: &mut clock::DetClock,
) -> Option<heur::PrimalCandidate> {
    match out {
        verify::completion_stage::RuleOutcome::Candidate(cand) => Some(cand),
        verify::completion_stage::RuleOutcome::PendingSkeletons(list) => {
            for skel in list {
                verify::completion_stage::skeleton::push_unique_skeleton(
                    pending_skeletons,
                    skel,
                    clock,
                );
            }
            None
        }
        verify::completion_stage::RuleOutcome::None if undecided => {
            let skel_hash = verify::check::hash_int_columns(km, &vals);
            memo.tried_int_hashes.remove(&skel_hash);
            memo.deferred_int_hashes.insert(skel_hash);
            verify::completion_stage::skeleton::push_unique_skeleton(
                pending_skeletons,
                verify::PendingSkeleton {
                    values: vals,
                    source: target.source,
                    rule: target.rule,
                    active_slot: target.active_slot,
                },
                clock,
            );
            None
        }
        verify::completion_stage::RuleOutcome::None => None,
    }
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
