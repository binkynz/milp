//! Chronological backtracking propagation loop for a single lock-fixing order.

use milp_core::{clock, domain, invariant, problem};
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

/// Side and value of a decision, its second literal, and whether it can be complemented.
type Decision = (domain::Side, i64, Option<trail::Literal>, bool);
pub(super) struct OrderLoopResult {
    pub(super) deepest_boxes: Option<Vec<trail::ColBox>>,
    pub(super) use_deepest: bool,
    pub(super) backtracks: usize,
    pub(super) backtrack_spent_sub_ticks: u64,
    pub(super) deepest_pos: usize,
    pub(super) pos: usize,
}

/// Whether the order goes on after a conflict.
enum Flow {
    Continue,
    Stop,
}

/// Chronological backtracking state of one order.
struct OrderWalk<'r, 'e, 's, O> {
    env: &'r OrderLoopEnv<'e>,
    state: &'r mut OrderLoopState<'s>,
    obs: &'r mut O,
    cancel: Option<&'r clock::CancelToken>,
    prop_spent_sub_ticks: u64,
    backtrack_spent_sub_ticks: u64,
    in_backtrack_revisit: bool,
    prop_active: bool,
    stack: Vec<super::PropFrame>,
    backtracks: usize,
    cur_fixed: usize,
    deepest_fixed: usize,
    pos: usize,
    deepest_pos: usize,
    /// Deepest-state boxes are copied only when a backtrack drops below their mark.
    deepest_mark: trail::TrailMark,
    deepest_boxes: Option<Vec<trail::ColBox>>,
}

impl<O: LockFixingObserver> OrderWalk<'_, '_, '_, O> {
    /// Fixes the ranked columns in order until all are fixed or the order must stop.
    fn run(&mut self, clock: &mut clock::DetClock) -> Result<(), invariant::Error> {
        while self.pos < self.state.ranked.len() {
            if clock.is_frame_expired() || clock::CancelToken::any_cancelled(self.cancel) {
                break;
            }
            if self.pos > self.deepest_pos {
                self.deepest_pos = self.pos;
                self.deepest_mark = self.state.cur_trail.mark();
                self.deepest_boxes = None;
                self.in_backtrack_revisit = false;
            }
            let forced_enable_val = self.pull_guard_forward(clock);
            let Some(&col) = self.state.ranked.get(self.pos) else {
                break;
            };
            let Some(spec) = self.env.km.columns().get(col) else {
                self.skip_to(self.pos);
                continue;
            };
            let Some(cbox) = self.state.cur_trail.box_of(spec.id) else {
                self.skip_to(self.pos);
                continue;
            };
            let (lo, hi) = verify::box_bounds_i64(&cbox);
            if lo >= hi {
                self.skip_to(self.pos);
                continue;
            }
            if self.must_yield() {
                break;
            }
            let decision = self.decide(col, spec.id, &cbox, forced_enable_val);
            match self.fix(spec.id, decision, clock)? {
                Flow::Continue => {}
                Flow::Stop => break,
            }
        }

        Ok(())
    }

    /// Marks order position `pos` as tried and moves past it.
    fn skip_to(&mut self, pos: usize) {
        self.obs.on_attempted(pos);
        self.pos = pos.saturating_add(1);
    }

    /// When the current column is a hub with uncovered rows, swaps its best open guard into the
    /// current position and returns the value that enables it.
    fn pull_guard_forward(&mut self, clock: &mut clock::DetClock) -> Option<i64> {
        let (state, pos) = (&mut *self.state, self.pos);
        state.guard_tracker.sync_from_trail(state.cur_trail, clock);
        let &cur_c = state.ranked.get(pos)?;
        if !state.guard_tracker.is_hub(cur_c) || state.guard_tracker.uncovered_rows == 0 {
            return None;
        }
        let (best_pos, enable_val) = state.guard_tracker.pick_best_guard(
            state.pos_of_col,
            pos,
            state.cur_trail,
            self.env.km,
            clock,
        )?;
        if best_pos != pos
            && let Some(&c_b) = state.ranked.get(best_pos)
        {
            state.ranked.swap(pos, best_pos);
            if let Some(pa) = state.pos_of_col.get_mut(cur_c) {
                *pa = Some(best_pos);
            }
            if let Some(pb) = state.pos_of_col.get_mut(c_b) {
                *pb = Some(pos);
            }
            self.obs.on_swap(pos, best_pos);
        }

        Some(enable_val)
    }

    /// Whether finishing at the observed cost per fixed integer exceeds the propagation budget.
    fn projected_overrun(&self) -> bool {
        ranking::projected_overrun(
            self.prop_spent_sub_ticks,
            self.deepest_fixed,
            self.state.ranked.len(),
            self.env.prop_budget_sub_ticks,
        )
    }

    const fn prop_budget_spent(&self) -> bool {
        self.prop_spent_sub_ticks >= self.env.prop_budget_sub_ticks
    }

    const fn backtrack_budget_spent(&self) -> bool {
        self.backtrack_spent_sub_ticks >= self.env.backtrack_budget_sub_ticks
    }

    /// Whether the order leaves the remaining budget to later ones.
    fn must_yield(&self) -> bool {
        // The pass price covers one refuted value per column; once a chronological
        // backtrack re-spends undone cascades, the order must still project to finish.
        // If an order stalls in backtracks before fixing half of the free integers
        // (`deepest_fixed * 2 < ranked.len()`), keep `deepest_boxes` intact and yield the
        // remaining budget to later orders; once past half, sweep forward greedily.
        !self.prop_active
            || self.prop_budget_spent()
            || (self.in_backtrack_revisit
                && self.backtrack_budget_spent()
                && self.deepest_fixed.saturating_mul(2) < self.state.ranked.len())
            || (self.backtracks > 0 && self.projected_overrun())
    }

    /// Side and value to fix, a second literal for a half-open box, and whether the complement may
    /// be tried after a conflict.
    fn decide(
        &self,
        col: usize,
        id: problem::column::Id,
        cbox: &trail::ColBox,
        forced_enable_val: Option<i64>,
    ) -> Decision {
        let metrics = self.env.metrics;
        let obj_c = metrics.obj_coeffs.get(col).copied().unwrap_or(0);
        if let Some(ev) = forced_enable_val
            && obj_c == 0
            && verify::in_endpoint_box_i64(cbox.lower, cbox.upper, ev)
        {
            let (_, hi) = verify::box_bounds_i64(cbox);
            let side = if ev == hi {
                domain::Side::Lower
            } else {
                domain::Side::Upper
            };
            return (side, ev, None, true);
        }
        let locks = self.env.st.locks.get(id);
        let pull_v = metrics.pull.get(col).copied().unwrap_or(0);

        ranking::choose_decision(cbox, id, obj_c, locks, pull_v, self.env.cfg.pref)
    }

    /// Pushes and propagates one decision, keeping it only when it holds.
    fn try_decision(
        &mut self,
        lit: trail::Literal,
        extra_lit: Option<trail::Literal>,
        clock: &mut clock::DetClock,
    ) -> Result<super::PushOutcome, invariant::Error> {
        let state = &mut *self.state;
        let mut scope = trail_scope::PropagationScope::new(state.cur_trail, state.prop);
        let trail_len = scope.trail().len();
        let (cur_trail, prop) = scope.parts();
        let outcome = ranking::try_push_and_propagate(
            &mut ranking::PropStepCtx {
                cur_trail,
                prop,
                st: self.env.st,
                level_id: self.env.level_id,
                prop_budget_sub_ticks: self.env.prop_budget_sub_ticks,
                prop_spent_sub_ticks: &mut self.prop_spent_sub_ticks,
                clock,
            },
            lit,
            extra_lit,
        )?;
        if outcome != super::PushOutcome::Ok {
            scope.rollback_and_record(clock);
            return Ok(outcome);
        }
        self.cur_fixed = self.cur_fixed.saturating_add(ranking::count_new_fixes(
            scope.trail(),
            trail_len,
            state.pos_of_col,
            state.fix_counter,
            clock,
        ));
        scope.commit();
        self.deepest_fixed = self.deepest_fixed.max(self.cur_fixed);

        Ok(outcome)
    }

    /// Books the propagation spent since `before` as backtracking work.
    const fn charge_backtrack(&mut self, before: u64) {
        self.backtrack_spent_sub_ticks = self
            .backtrack_spent_sub_ticks
            .saturating_add(self.prop_spent_sub_ticks.saturating_sub(before));
    }

    /// Fixes the current column, flipping the decision or unwinding the stack on a conflict.
    fn fix(
        &mut self,
        id: problem::column::Id,
        (side, val, extra_lit, can_complement): Decision,
        clock: &mut clock::DetClock,
    ) -> Result<Flow, invariant::Error> {
        let trail_mark = self.state.cur_trail.mark();
        let prop_mark = self.state.prop.mark();
        let fixed_before = self.cur_fixed;
        let prop_before = self.prop_spent_sub_ticks;
        let outcome = self.try_decision(trail::Literal::new(id, side, val), extra_lit, clock)?;
        if self.in_backtrack_revisit {
            self.charge_backtrack(prop_before);
            self.obs.on_revisit_step();
        }
        match outcome {
            super::PushOutcome::Ok => {
                if can_complement {
                    self.stack.push(super::PropFrame {
                        pos: self.pos,
                        fixed_before,
                        col: id,
                        side,
                        val,
                        trail_mark,
                        prop_mark,
                    });
                }
                self.skip_to(self.pos);
                return Ok(Flow::Continue);
            }
            super::PushOutcome::BudgetExpired => return Ok(Flow::Stop),
            super::PushOutcome::Conflict => {}
        }

        if can_complement
            && let Some(comp_lit) = ranking::complement_literal(id, side, val)
            && self.flip(comp_lit, clock)?
        {
            return Ok(Flow::Continue);
        }
        if !self.prop_active {
            return Ok(Flow::Stop);
        }
        if self.prop_budget_spent()
            || self.backtrack_budget_spent()
            || (self.backtracks > 0 && self.projected_overrun())
        {
            self.move_on_from(self.pos);
            return Ok(Flow::Continue);
        }

        self.unwind(clock)
    }

    /// Tries the complement of a refuted decision; `true` when it holds.
    fn flip(
        &mut self,
        comp_lit: trail::Literal,
        clock: &mut clock::DetClock,
    ) -> Result<bool, invariant::Error> {
        let prop_before = self.prop_spent_sub_ticks;
        let outcome = self.try_decision(comp_lit, None, clock)?;
        if self.in_backtrack_revisit {
            self.charge_backtrack(prop_before);
            self.obs.on_revisit_flip_step();
        }
        if outcome == super::PushOutcome::BudgetExpired {
            self.prop_active = false;
        }

        Ok(outcome == super::PushOutcome::Ok)
    }

    /// Leaves the column at `pos` open once the budget for resolving its conflict is spent. A spent
    /// backtrack budget also ends all backtracking of earlier columns.
    fn move_on_from(&mut self, pos: usize) {
        if self.backtrack_budget_spent() {
            self.stack.clear();
            self.obs.on_backtrack_budget_hit();
        }
        self.skip_to(pos);
    }

    /// Unwinds to the deepest earlier decision whose complement holds.
    fn unwind(&mut self, clock: &mut clock::DetClock) -> Result<Flow, invariant::Error> {
        while let Some(prev) = self.stack.pop() {
            if prev.pos < self.deepest_pos && self.deepest_boxes.is_none() {
                self.state.cur_trail.rollback_to(self.deepest_mark);
                self.deepest_boxes = Some(self.state.cur_trail.boxes().to_vec());
                self.obs.on_snapshot_deepest();
                clock.record(clock::CounterFamily::Scan, self.env.ncols_ops);
            }
            self.state.cur_trail.rollback_to(prev.trail_mark);
            self.state.prop.rollback_to(prev.prop_mark);
            self.state.prop.record_pending_work(clock);
            self.state
                .guard_tracker
                .on_rollback(self.state.cur_trail.len());
            self.obs.on_unwind_from(prev.pos);
            self.cur_fixed = prev.fixed_before;
            self.backtracks = self.backtracks.saturating_add(1);
            if clock.is_frame_expired() || clock::CancelToken::any_cancelled(self.cancel) {
                return Ok(Flow::Stop);
            }
            if let Some(comp_lit) = ranking::complement_literal(prev.col, prev.side, prev.val) {
                let prop_before = self.prop_spent_sub_ticks;
                let outcome = self.try_decision(comp_lit, None, clock)?;
                self.charge_backtrack(prop_before);
                match outcome {
                    super::PushOutcome::Ok => {
                        self.skip_to(prev.pos);
                        self.in_backtrack_revisit = self.pos <= self.deepest_pos;
                        return Ok(Flow::Continue);
                    }
                    super::PushOutcome::BudgetExpired => {
                        self.prop_active = false;
                        return Ok(Flow::Stop);
                    }
                    super::PushOutcome::Conflict => {}
                }
            }
            if self.prop_budget_spent() || self.backtrack_budget_spent() || self.projected_overrun()
            {
                self.move_on_from(prev.pos);
                self.in_backtrack_revisit = self.pos <= self.deepest_pos;
                return Ok(Flow::Continue);
            }
        }

        Ok(Flow::Stop)
    }
}

pub(super) fn run_fixing_order_loop(
    env: &OrderLoopEnv<'_>,
    state: &mut OrderLoopState<'_>,
    obs: &mut impl LockFixingObserver,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<OrderLoopResult, invariant::Error> {
    let deepest_mark = state.cur_trail.mark();
    let mut order_frame = clock.push_frame_sub_ticks(env.order_cap);
    let mut walk = OrderWalk {
        env,
        state,
        obs,
        cancel,
        prop_spent_sub_ticks: 0,
        backtrack_spent_sub_ticks: 0,
        in_backtrack_revisit: false,
        prop_active: env.initial_prop_ok,
        stack: Vec::new(),
        backtracks: 0,
        cur_fixed: 0,
        deepest_fixed: 0,
        pos: 0,
        deepest_pos: 0,
        deepest_mark,
        deepest_boxes: None,
    };
    walk.run(order_frame.clock_mut())?;
    let use_deepest = walk.deepest_boxes.is_some()
        && walk.pos <= walk.deepest_pos
        && walk.cur_fixed <= walk.deepest_fixed;

    Ok(OrderLoopResult {
        deepest_boxes: walk.deepest_boxes,
        use_deepest,
        backtracks: walk.backtracks,
        backtrack_spent_sub_ticks: walk.backtrack_spent_sub_ticks,
        deepest_pos: walk.deepest_pos,
        pos: walk.pos,
    })
}
