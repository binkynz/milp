//! Chronological backtracking propagation loop for a single lock-fixing order.

use milp_core::{clock, domain, problem};
use milp_model::kernel::{model, propagation, structure, trail, trail_scope};

use super::LockFixingObserver;
use super::guard_cover;
use super::ranking;
use crate::verify;

pub(super) struct OrderLoopEnv<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) metrics: &'a super::OrderMetrics,
    pub(super) level_id: problem::objective::LevelId,
    pub(super) cfg: super::OrderConfig,
    pub(super) order_cap: u64,
    pub(super) prop_budget_sub_ticks: u64,
    pub(super) backtrack_budget_sub_ticks: u64,
    pub(super) initial_prop_ok: bool,
    pub(super) ncols_ops: u64,
}

pub(super) struct OrderLoopState<'a> {
    pub(super) ranked: &'a mut [usize],
    pub(super) pos_of_col: &'a mut [Option<usize>],
    pub(super) cur_trail: &'a mut trail::Trail,
    pub(super) prop: &'a mut propagation::Propagation,
    pub(super) guard_tracker: &'a mut guard_cover::GuardCoverTracker,
    pub(super) fix_counter: &'a mut ranking::FixCounter,
}

pub(super) struct OrderLoopResult {
    pub(super) deepest_boxes: Option<Vec<trail::ColBox>>,
    pub(super) use_deepest: bool,
    pub(super) backtracks: usize,
    pub(super) backtrack_spent_sub_ticks: u64,
    pub(super) deepest_pos: usize,
    pub(super) pos: usize,
}

pub(super) fn run_fixing_order_loop(
    env: &OrderLoopEnv<'_>,
    state: &mut OrderLoopState<'_>,
    obs: &mut impl LockFixingObserver,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> OrderLoopResult {
    let OrderLoopEnv {
        km,
        st,
        metrics,
        level_id,
        cfg,
        order_cap,
        prop_budget_sub_ticks,
        backtrack_budget_sub_ticks,
        initial_prop_ok,
        ncols_ops,
    } = *env;

    let mut prop_spent_sub_ticks = 0_u64;
    let mut backtrack_spent_sub_ticks = 0_u64;
    let mut in_backtrack_revisit = false;
    let mut prop_active = initial_prop_ok;

    let mut stack: Vec<super::PropFrame> = Vec::new();
    let mut backtracks = 0_usize;
    let mut cur_fixed = 0_usize;
    let mut deepest_fixed = 0_usize;
    let mut pos = 0_usize;
    let mut deepest_pos = 0_usize;
    // Deepest-state boxes are copied only when a backtrack drops below their mark.
    let mut deepest_mark = state.cur_trail.mark();
    let mut deepest_boxes: Option<Vec<trail::ColBox>> = None;

    {
        let mut order_frame = clock.push_frame_sub_ticks(order_cap);
        let o_clk = order_frame.clock_mut();

        while pos < state.ranked.len() {
            if o_clk.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            if pos > deepest_pos {
                deepest_pos = pos;
                deepest_mark = state.cur_trail.mark();
                deepest_boxes = None;
                in_backtrack_revisit = false;
            }

            state.guard_tracker.sync_from_trail(state.cur_trail, o_clk);
            let mut forced_enable_val: Option<i64> = None;
            if let Some(&cur_c) = state.ranked.get(pos)
                && state.guard_tracker.is_hub(cur_c)
                && state.guard_tracker.uncovered_rows > 0
                && let Some((best_pos, enable_val)) = state.guard_tracker.pick_best_guard(
                    state.pos_of_col,
                    pos,
                    state.cur_trail,
                    km,
                    o_clk,
                )
            {
                if best_pos != pos
                    && let (Some(&c_a), Some(&c_b)) =
                        (state.ranked.get(pos), state.ranked.get(best_pos))
                {
                    state.ranked.swap(pos, best_pos);
                    if let Some(pa) = state.pos_of_col.get_mut(c_a) {
                        *pa = Some(best_pos);
                    }
                    if let Some(pb) = state.pos_of_col.get_mut(c_b) {
                        *pb = Some(pos);
                    }
                    obs.on_swap(pos, best_pos);
                }
                forced_enable_val = Some(enable_val);
            }

            let Some(&col) = state.ranked.get(pos) else {
                break;
            };
            let Some(spec) = km.columns().get(col) else {
                obs.on_attempted(pos);
                pos = pos.saturating_add(1);
                continue;
            };
            let Some(cbox) = state.cur_trail.box_of(spec.id) else {
                obs.on_attempted(pos);
                pos = pos.saturating_add(1);
                continue;
            };
            let (lo, hi) = verify::box_bounds_i64(&cbox);
            if lo >= hi {
                obs.on_attempted(pos);
                pos = pos.saturating_add(1);
                continue;
            }
            // The pass price covers one refuted value per column; once a chronological
            // backtrack re-spends undone cascades, the order must still project to finish.
            // If an order stalls in backtracks before fixing half of the free integers
            // (`deepest_fixed * 2 < ranked.len()`), keep `deepest_boxes` intact and yield the
            // remaining budget to later orders; once past half, sweep forward greedily.
            if !prop_active
                || prop_spent_sub_ticks >= prop_budget_sub_ticks
                || (in_backtrack_revisit
                    && backtrack_spent_sub_ticks >= backtrack_budget_sub_ticks
                    && deepest_fixed.saturating_mul(2) < state.ranked.len())
                || backtracks > 0
                    && ranking::projected_overrun(
                        prop_spent_sub_ticks,
                        deepest_fixed,
                        state.ranked.len(),
                        prop_budget_sub_ticks,
                    )
            {
                break;
            }

            let locks = st.locks.get(spec.id);
            let obj_c = metrics.obj_coeffs.get(col).copied().unwrap_or(0);
            let pull_v = metrics.pull.get(col).copied().unwrap_or(0);
            let (side, val, extra_lit, can_complement) = if let Some(ev) = forced_enable_val
                && obj_c == 0
                && verify::in_endpoint_box_i64(cbox.lower, cbox.upper, ev)
            {
                let s = if ev == hi {
                    domain::Side::Lower
                } else {
                    domain::Side::Upper
                };
                (s, ev, None, true)
            } else {
                ranking::choose_decision(&cbox, spec.id, obj_c, locks, pull_v, cfg.pref)
            };

            let mut scope = trail_scope::PropagationScope::new(state.cur_trail, state.prop);
            let trail_mark = scope.mark();
            let trail_len = scope.trail().len();
            let prop_mark = scope.prop_mark();
            let lit = trail::Literal::new(spec.id, side, val);
            let prop_before_step = prop_spent_sub_ticks;
            let (tr_ref, prop_ref) = scope.parts();
            let mut step_ctx = ranking::PropStepCtx {
                cur_trail: tr_ref,
                prop: prop_ref,
                st,
                level_id,
                prop_budget_sub_ticks,
                prop_spent_sub_ticks: &mut prop_spent_sub_ticks,
                clock: o_clk,
            };
            let outcome = ranking::try_push_and_propagate(&mut step_ctx, lit, extra_lit);
            if in_backtrack_revisit {
                backtrack_spent_sub_ticks = backtrack_spent_sub_ticks
                    .saturating_add(prop_spent_sub_ticks.saturating_sub(prop_before_step));
                obs.on_revisit_step();
            }

            match outcome {
                super::PushOutcome::Ok => {
                    let fixed_before = cur_fixed;
                    cur_fixed = cur_fixed.saturating_add(ranking::count_new_fixes(
                        scope.trail(),
                        trail_len,
                        state.pos_of_col,
                        state.fix_counter,
                        o_clk,
                    ));
                    scope.commit();
                    deepest_fixed = deepest_fixed.max(cur_fixed);
                    if can_complement {
                        stack.push(super::PropFrame {
                            pos,
                            fixed_before,
                            col: spec.id,
                            side,
                            val,
                            trail_mark,
                            prop_mark,
                        });
                    }
                    obs.on_attempted(pos);
                    pos = pos.saturating_add(1);
                }
                super::PushOutcome::BudgetExpired => {
                    scope.rollback_and_record(o_clk);
                    break;
                }
                super::PushOutcome::Conflict => {
                    scope.rollback_and_record(o_clk);

                    let cur_flipped = can_complement
                        && ranking::complement_literal(spec.id, side, val).is_some_and(
                            |comp_lit| {
                                let mut flip_scope =
                                    trail_scope::PropagationScope::new(state.cur_trail, state.prop);
                                let prop_before_flip = prop_spent_sub_ticks;
                                let (tr_ref, prop_ref) = flip_scope.parts();
                                let mut flip_ctx = ranking::PropStepCtx {
                                    cur_trail: tr_ref,
                                    prop: prop_ref,
                                    st,
                                    level_id,
                                    prop_budget_sub_ticks,
                                    prop_spent_sub_ticks: &mut prop_spent_sub_ticks,
                                    clock: o_clk,
                                };
                                let flip_out =
                                    ranking::try_push_and_propagate(&mut flip_ctx, comp_lit, None);
                                if in_backtrack_revisit {
                                    backtrack_spent_sub_ticks = backtrack_spent_sub_ticks
                                        .saturating_add(
                                            prop_spent_sub_ticks.saturating_sub(prop_before_flip),
                                        );
                                    obs.on_revisit_flip_step();
                                }
                                match flip_out {
                                    super::PushOutcome::Ok => {
                                        cur_fixed =
                                            cur_fixed.saturating_add(ranking::count_new_fixes(
                                                flip_scope.trail(),
                                                trail_len,
                                                state.pos_of_col,
                                                state.fix_counter,
                                                o_clk,
                                            ));
                                        flip_scope.commit();
                                        deepest_fixed = deepest_fixed.max(cur_fixed);
                                        true
                                    }
                                    super::PushOutcome::BudgetExpired => {
                                        flip_scope.rollback_and_record(o_clk);
                                        prop_active = false;
                                        false
                                    }
                                    super::PushOutcome::Conflict => {
                                        flip_scope.rollback_and_record(o_clk);
                                        false
                                    }
                                }
                            },
                        );

                    if cur_flipped {
                        continue;
                    }
                    if !prop_active {
                        break;
                    }
                    if prop_spent_sub_ticks >= prop_budget_sub_ticks
                        || backtrack_spent_sub_ticks >= backtrack_budget_sub_ticks
                        || (backtracks > 0
                            && ranking::projected_overrun(
                                prop_spent_sub_ticks,
                                deepest_fixed,
                                state.ranked.len(),
                                prop_budget_sub_ticks,
                            ))
                    {
                        if backtrack_spent_sub_ticks >= backtrack_budget_sub_ticks {
                            stack.clear();
                            obs.on_backtrack_budget_hit();
                        }
                        obs.on_attempted(pos);
                        pos = pos.saturating_add(1);
                        continue;
                    }

                    let mut unwound = false;
                    while let Some(prev) = stack.pop() {
                        if prev.pos < deepest_pos && deepest_boxes.is_none() {
                            state.cur_trail.rollback_to(deepest_mark);
                            deepest_boxes = Some(state.cur_trail.boxes().to_vec());
                            obs.on_snapshot_deepest();
                            o_clk.record(clock::CounterFamily::Scan, ncols_ops);
                        }
                        state.cur_trail.rollback_to(prev.trail_mark);
                        state.prop.rollback_to(prev.prop_mark);
                        state.prop.record_pending_work(o_clk);
                        state.guard_tracker.on_rollback(state.cur_trail.len());
                        obs.on_unwind_from(prev.pos);
                        cur_fixed = prev.fixed_before;
                        backtracks = backtracks.saturating_add(1);
                        if o_clk.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                            break;
                        }
                        if let Some(comp_lit) =
                            ranking::complement_literal(prev.col, prev.side, prev.val)
                        {
                            let mut unwind_scope =
                                trail_scope::PropagationScope::new(state.cur_trail, state.prop);
                            let u_len = unwind_scope.trail().len();
                            let prop_before_unwind = prop_spent_sub_ticks;
                            let (tr_ref, prop_ref) = unwind_scope.parts();
                            let mut unwind_ctx = ranking::PropStepCtx {
                                cur_trail: tr_ref,
                                prop: prop_ref,
                                st,
                                level_id,
                                prop_budget_sub_ticks,
                                prop_spent_sub_ticks: &mut prop_spent_sub_ticks,
                                clock: o_clk,
                            };
                            let unwind_out =
                                ranking::try_push_and_propagate(&mut unwind_ctx, comp_lit, None);
                            backtrack_spent_sub_ticks = backtrack_spent_sub_ticks.saturating_add(
                                prop_spent_sub_ticks.saturating_sub(prop_before_unwind),
                            );
                            match unwind_out {
                                super::PushOutcome::Ok => {
                                    cur_fixed = cur_fixed.saturating_add(ranking::count_new_fixes(
                                        unwind_scope.trail(),
                                        u_len,
                                        state.pos_of_col,
                                        state.fix_counter,
                                        o_clk,
                                    ));
                                    unwind_scope.commit();
                                    deepest_fixed = deepest_fixed.max(cur_fixed);
                                    obs.on_attempted(prev.pos);
                                    pos = prev.pos.saturating_add(1);
                                    in_backtrack_revisit = pos <= deepest_pos;
                                    unwound = true;
                                    break;
                                }
                                super::PushOutcome::BudgetExpired => {
                                    unwind_scope.rollback_and_record(o_clk);
                                    prop_active = false;
                                    break;
                                }
                                super::PushOutcome::Conflict => {
                                    unwind_scope.rollback_and_record(o_clk);
                                }
                            }
                        }
                        if prop_spent_sub_ticks >= prop_budget_sub_ticks
                            || backtrack_spent_sub_ticks >= backtrack_budget_sub_ticks
                            || ranking::projected_overrun(
                                prop_spent_sub_ticks,
                                deepest_fixed,
                                state.ranked.len(),
                                prop_budget_sub_ticks,
                            )
                        {
                            if backtrack_spent_sub_ticks >= backtrack_budget_sub_ticks {
                                stack.clear();
                                obs.on_backtrack_budget_hit();
                            }
                            obs.on_attempted(prev.pos);
                            pos = prev.pos.saturating_add(1);
                            in_backtrack_revisit = pos <= deepest_pos;
                            unwound = true;
                            break;
                        }
                    }

                    if !prop_active || !unwound {
                        break;
                    }
                }
            }
        }
    }

    let _ = prop_active;
    let use_deepest = deepest_boxes.is_some() && pos <= deepest_pos && cur_fixed <= deepest_fixed;

    OrderLoopResult {
        deepest_boxes,
        use_deepest,
        backtracks,
        backtrack_spent_sub_ticks,
        deepest_pos,
        pos,
    }
}
