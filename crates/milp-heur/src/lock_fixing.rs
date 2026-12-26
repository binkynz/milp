//! Multi-order lock-, degree-, tight-row-, and objective-guided constraint
//! propagation fixing with chronological backtracking.
//!
//! Seeds and repairs initial domains via [`interval_sweep::sweep_in_place`],
//! then sequentially fixes integer columns along lock, degree, objective, and
//! tight-row priority orders using incremental [`propagation::Propagation`]
//! and bounded `PropFrame` chronological backtracking before final sweep and
//! exact continuous completion.
//! Each order draws at most one priced fixing pass
//! ([`propagation::Propagation::fixing_pass_ops_for`]) from the remaining job budget; after a
//! backtrack it stops once its cost per fixed integer projects past that pass, leaving the rest
//! to later orders.

use std::sync::Arc;

use milp_core::{clock, domain, problem, util};
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::policy;

use crate::verify::completion_stage::{
    CompletionTarget, Findings, prepare_completion_context, setup, skeleton,
};
use crate::{self as heur, adapter_budget, interval_sweep, verify};

mod corners;
mod guard_cover;
mod order_loop;
mod ranking;
mod sweep_pass;

#[cfg(test)]
mod tests;

pub(crate) struct LockFixingSuiteOpts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) frame_budget_sub_ticks: Option<u64>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

trait LockFixingObserver {
    fn on_order_start(&mut self, _ranked_len: usize, _backtrack_budget_sub_ticks: u64) {}
    fn on_swap(&mut self, _a: usize, _b: usize) {}
    fn on_attempted(&mut self, _pos: usize) {}
    fn on_revisit_step(&mut self) {}
    fn on_revisit_flip_step(&mut self) {}
    fn on_backtrack_budget_hit(&mut self) {}
    fn on_snapshot_deepest(&mut self) {}
    fn on_unwind_from(&mut self, _pos: usize) {}
    fn on_order_finish(
        &mut self,
        _backtracks: usize,
        _backtrack_spent_sub_ticks: u64,
        _use_deepest: bool,
        _deepest_pos: usize,
        _pos: usize,
    ) {
    }
}

struct NoopObserver;

impl LockFixingObserver for NoopObserver {}

#[derive(Clone, Debug, Default)]
pub(crate) struct LockFixingSuiteResult {
    pub(crate) candidate: Option<heur::PrimalCandidate>,
    pub(crate) skeletons: Vec<verify::PendingSkeleton>,
    pub(crate) partial: Option<Vec<i64>>,
    pub(crate) fixed: Vec<(problem::column::Id, i64)>,
    pub(crate) free_integers: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FixingOrder {
    LockScore,
    CoupledSlack,
    DegreeFirst,
    ObjectiveWeighted,
    TightRowDegree,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum PrefRule {
    LocksThenCost,
    PullThenLocks,
    CostEnd,
    LocksThenPull,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct OrderConfig {
    pub(super) order: FixingOrder,
    pub(super) pref: PrefRule,
}

pub(super) const ORDER_CONFIGS: [OrderConfig; 5] = [
    OrderConfig {
        order: FixingOrder::LockScore,
        pref: PrefRule::LocksThenCost,
    },
    OrderConfig {
        order: FixingOrder::CoupledSlack,
        pref: PrefRule::PullThenLocks,
    },
    OrderConfig {
        order: FixingOrder::DegreeFirst,
        pref: PrefRule::CostEnd,
    },
    OrderConfig {
        order: FixingOrder::ObjectiveWeighted,
        pref: PrefRule::CostEnd,
    },
    OrderConfig {
        order: FixingOrder::TightRowDegree,
        pref: PrefRule::LocksThenPull,
    },
];

pub(super) struct PropFrame {
    pub(super) pos: usize,
    pub(super) fixed_before: usize,
    pub(super) col: problem::column::Id,
    pub(super) side: domain::Side,
    pub(super) val: i64,
    pub(super) trail_mark: trail::TrailMark,
    pub(super) prop_mark: propagation::Checkpoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PushOutcome {
    Ok,
    Conflict,
    BudgetExpired,
}

pub(super) struct OrderMetrics {
    pub(super) obj_coeffs: Vec<i64>,
    pub(super) unweighted_deg: Vec<u64>,
    pub(super) row_deg: Vec<u64>,
    pub(super) coupling_deg: Vec<u64>,
    pub(super) slack_score: Vec<u64>,
    pub(super) span_score: Vec<u64>,
    pub(super) pull: Vec<i128>,
    pub(super) has_nonzero_int_cost: bool,
}

pub(crate) fn run_lock_fixing_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    lp_policy: &policy::LpBridgePolicy,
    opts: LockFixingSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<LockFixingSuiteResult, heur::HeurError> {
    run_lock_fixing_observed(
        km,
        st_opt,
        lp_policy,
        opts,
        cancel,
        clock,
        &mut NoopObserver,
    )
}

/// Keeps `vals` when it violates some row, but fewer than the best partial point so far.
fn keep_less_violated(best: &mut Option<(usize, Vec<i64>)>, viol: usize, vals: &[i64]) {
    if viol > 0 && best.as_ref().is_none_or(|(bv, _)| viol < *bv) {
        *best = Some((viol, vals.to_vec()));
    }
}

/// Partial assignment of one order, ranked by violated rows, then by fixed columns.
struct PartialFixingSnapshot {
    viol_rank: usize,
    inv_fixed: usize,
    seed: Vec<i64>,
    fixed: Vec<(problem::column::Id, i64)>,
    free_integers: usize,
}

/// Read-only inputs shared by every fixing order.
struct LockFixingCtx<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    lp_policy: &'a policy::LpBridgePolicy,
    target: CompletionTarget,
    level_id: problem::objective::LevelId,
    metrics: &'a OrderMetrics,
    base_trail: &'a trail::Trail,
    /// Whether `base_trail` is at its propagation fixpoint.
    base_settled: bool,
    base_prop_mark: propagation::Checkpoint,
    /// Priced cost of one complete fixing pass.
    pass_cost: u64,
    budget: adapter_budget::FrameBudget,
    cancel: Option<&'a clock::CancelToken>,
}

/// Propagator and buffers reused by every fixing order.
struct OrderScratch {
    prop: propagation::Propagation,
    guard_tracker: guard_cover::GuardCoverTracker,
    fix_counter: ranking::FixCounter,
    pos_of_col: Vec<Option<usize>>,
    rank_keys: Vec<ranking::RankKey>,
    ranked: Vec<usize>,
}

/// Points the run has collected.
#[derive(Default)]
struct LockFixingState {
    found: Findings,
    /// Fewest violated rows seen, with their point.
    best_partial: Option<(usize, Vec<i64>)>,
    best_fixing: Option<PartialFixingSnapshot>,
}

/// Point one fixing order ends with.
struct OrderPoint {
    vals: Vec<i64>,
    /// Boxes the order reached; `vals` lies inside.
    boxes: Vec<trail::ColBox>,
    fixed: Vec<(problem::column::Id, i64)>,
    /// Whether the frame expired or the run was cancelled while fixing.
    frame_stopped: bool,
}

/// Fixes the free integers along one order, within `order_rem` sub-ticks. `None` when nothing is
/// left to fix or the ranking spent the frame.
fn run_order(
    ctx: &LockFixingCtx<'_>,
    cfg: OrderConfig,
    order_rem: Option<u64>,
    scratch: &mut OrderScratch,
    obs: &mut impl LockFixingObserver,
    clock: &mut clock::DetClock,
) -> Result<Option<OrderPoint>, heur::HeurError> {
    let (km, st) = (ctx.km, ctx.st);
    let OrderScratch {
        prop,
        guard_tracker,
        fix_counter,
        pos_of_col,
        rank_keys,
        ranked,
    } = scratch;
    ranking::rank_free_integers_into(
        km,
        st,
        ctx.base_trail,
        ctx.metrics,
        cfg.order,
        rank_keys,
        ranked,
        clock,
    );
    if ranked.is_empty() || clock.is_frame_expired() {
        return Ok(None);
    }
    pos_of_col.fill(None);
    for (idx, &c) in ranked.iter().enumerate() {
        if let Some(slot) = pos_of_col.get_mut(c) {
            *slot = Some(idx);
        }
    }

    prop.rollback_to(ctx.base_prop_mark);
    // Undoing the previous order is stage work, not this order's propagation.
    prop.record_pending_work(clock);
    let mut cur_trail = ctx.base_trail.clone();
    let guard_ops = guard_tracker.reset_and_sync(&cur_trail);
    let order_cap = ranking::order_budget_cap(order_rem, ctx.pass_cost);
    let backtrack_budget_sub_ticks = (order_cap / 16).max(1);
    obs.on_order_start(ranked.len(), backtrack_budget_sub_ticks);
    // Per-order setup: the dense position map (`ncols` fill plus one store per
    // ranked column), the trail copy, and the guard reset.
    let ncols_ops = util::sat_u64(km.num_cols());
    clock.record(
        clock::CounterFamily::Scan,
        ncols_ops
            .saturating_add(util::sat_u64(ranked.len()))
            .saturating_add(setup::trail_clone_ops(ctx.base_trail))
            .saturating_add(guard_ops),
    );

    let loop_env = order_loop::OrderLoopEnv {
        km,
        st,
        metrics: ctx.metrics,
        level_id: ctx.level_id,
        cfg,
        order_cap,
        prop_budget_sub_ticks: order_cap,
        backtrack_budget_sub_ticks,
        initial_prop_ok: ctx.base_settled,
        ncols_ops,
    };
    let mut loop_state = order_loop::OrderLoopState {
        ranked,
        pos_of_col,
        cur_trail: &mut cur_trail,
        prop,
        guard_tracker,
        fix_counter,
    };
    let loop_res =
        order_loop::run_fixing_order_loop(&loop_env, &mut loop_state, obs, ctx.cancel, clock)?;
    let frame_stopped = clock.is_frame_expired() || clock::CancelToken::any_cancelled(ctx.cancel);
    obs.on_order_finish(
        loop_res.backtracks,
        loop_res.backtrack_spent_sub_ticks,
        loop_res.use_deepest,
        loop_res.deepest_pos,
        loop_res.pos,
    );
    let boxes = match loop_res.deepest_boxes {
        Some(boxes) if loop_res.use_deepest => boxes,
        _ => cur_trail.boxes().to_vec(),
    };

    let (vals, fixed) = point_of_boxes(ctx, ranked, &boxes, clock);

    Ok(Some(OrderPoint {
        vals,
        boxes,
        fixed,
        frame_stopped,
    }))
}

/// Seeds a point inside `boxes` and lists the ranked columns they fix.
fn point_of_boxes(
    ctx: &LockFixingCtx<'_>,
    ranked: &[usize],
    boxes: &[trail::ColBox],
    clock: &mut clock::DetClock,
) -> (Vec<i64>, Vec<(problem::column::Id, i64)>) {
    let km = ctx.km;
    let mut fixed = Vec::new();
    for &col in ranked {
        if let Some(spec) = km.columns().get(col)
            && let Some(val) = boxes.get(col).and_then(|b| b.fixed_value())
        {
            fixed.push((spec.id, val));
        }
    }
    let vals = corners::seed_vals_from_boxes(km, ctx.st, &ctx.metrics.obj_coeffs, boxes);
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(
            ranked
                .len()
                .saturating_add(km.num_cols())
                .div_ceil(8)
                .max(1),
        )
        .unwrap_or(1),
    );

    (vals, fixed)
}

/// Sweeps the point of one order in the search share of the frame. Returns its violated rows and
/// whether every row holds, or `None` when no share is left.
fn sweep_order_point(
    ctx: &LockFixingCtx<'_>,
    point: &mut OrderPoint,
    clock: &mut clock::DetClock,
) -> Option<(usize, bool)> {
    let sweep_rem = ctx
        .budget
        .split
        .zip(ctx.budget.total_left(clock))
        .map(|((_, reserve), left)| left.saturating_sub(reserve));
    if sweep_rem == Some(0) {
        return None;
    }
    let mut frame = clock.push_frame_sub_ticks(sweep_rem.unwrap_or(u64::MAX / 4));
    let inc = interval_sweep::sweep_widened(
        ctx.km,
        &point.boxes,
        &mut point.vals,
        &ctx.metrics.obj_coeffs,
        2,
        &mut frame,
    )?;

    Some((inc.total_violated(), inc.is_all_satisfied()))
}

impl LockFixingState {
    /// Sweeps and completes the point of one order over `free_integers` columns. Returns `true` when
    /// the later orders need not run: the budget is spent, or the point improved the candidate.
    fn finish_order(
        &mut self,
        ctx: &LockFixingCtx<'_>,
        mut point: OrderPoint,
        free_integers: usize,
        clock: &mut clock::DetClock,
    ) -> Result<bool, heur::HeurError> {
        let (km, cancel) = (ctx.km, ctx.cancel);
        let swept = if point.frame_stopped {
            None
        } else {
            sweep_order_point(ctx, &mut point, clock)
        };
        if let Some((viol, _)) = swept {
            keep_less_violated(&mut self.best_partial, viol, &point.vals);
        }
        let OrderPoint {
            vals,
            fixed,
            frame_stopped,
            ..
        } = point;
        self.keep_best_fixing(swept.map(|(viol, _)| viol), &vals, fixed, free_integers);

        if frame_stopped {
            if !clock::CancelToken::any_cancelled(cancel) {
                let outcome = skeleton::complete_current_or_partial_i64(
                    km,
                    &vals,
                    self.best_partial.as_ref().map(|(_, p)| p.as_slice()),
                    ctx.lp_policy,
                    ctx.target,
                    cancel,
                    clock,
                )?;
                self.found.record(outcome, clock);
            }
            return Ok(true);
        }

        let integer_ok = swept.is_some_and(|(_, all_satisfied)| all_satisfied)
            || (!clock.is_frame_expired()
                && verify::has_continuous_columns(km)
                && verify::pure_integer_rows_satisfied(km, &vals, clock));
        if !integer_ok {
            return Ok(false);
        }
        let outcome =
            skeleton::complete_or_defer_i64(km, &vals, ctx.lp_policy, ctx.target, cancel, clock)?;

        Ok(self.found.record(outcome, clock))
    }

    /// Keeps the fixing when it covers at least half the free integers and ranks best so far.
    fn keep_best_fixing(
        &mut self,
        viol: Option<usize>,
        vals: &[i64],
        fixed: Vec<(problem::column::Id, i64)>,
        free_integers: usize,
    ) {
        if free_integers == 0 || fixed.len().saturating_mul(2) < free_integers {
            return;
        }
        let viol_rank = viol.unwrap_or(usize::MAX);
        let inv_fixed = usize::MAX.saturating_sub(fixed.len());
        if self
            .best_fixing
            .as_ref()
            .is_none_or(|best| (viol_rank, inv_fixed) < (best.viol_rank, best.inv_fixed))
        {
            self.best_fixing = Some(PartialFixingSnapshot {
                viol_rank,
                inv_fixed,
                seed: vals.to_vec(),
                fixed,
                free_integers,
            });
        }
    }

    fn into_result(self) -> LockFixingSuiteResult {
        let partial = self
            .best_partial
            .map(|(_, p)| p)
            .or_else(|| self.best_fixing.as_ref().map(|best| best.seed.clone()));
        let (fixed, free_integers) = self
            .best_fixing
            .map_or((Vec::new(), 0), |best| (best.fixed, best.free_integers));
        LockFixingSuiteResult {
            candidate: self.found.best,
            skeletons: self.found.skeletons,
            partial,
            fixed,
            free_integers,
        }
    }
}

/// Runs the fixing orders until the budget ends or one improves the candidate.
fn run_orders(
    ctx: &LockFixingCtx<'_>,
    prop: propagation::Propagation,
    state: &mut LockFixingState,
    obs: &mut impl LockFixingObserver,
    clock: &mut clock::DetClock,
) -> Result<(), heur::HeurError> {
    let ncols = ctx.km.num_cols();
    let mut scratch = OrderScratch {
        prop,
        guard_tracker: guard_cover::GuardCoverTracker::build(ctx.km, ctx.st, clock),
        fix_counter: ranking::FixCounter {
            stamp: vec![0; ncols],
            generation: 0,
        },
        pos_of_col: vec![None; ncols],
        rank_keys: Vec::new(),
        ranked: Vec::new(),
    };
    clock.record(clock::CounterFamily::Scan, ranking::usize_ops(ncols));
    let active_orders = ORDER_CONFIGS.into_iter().filter(|cfg| {
        !matches!(cfg.order, FixingOrder::ObjectiveWeighted) || ctx.metrics.has_nonzero_int_cost
    });
    for cfg in active_orders {
        let order_rem = ctx
            .budget
            .search_left(clock)
            .or_else(|| ctx.budget.total_left(clock));
        if clock.is_frame_expired()
            || order_rem == Some(0)
            || clock::CancelToken::any_cancelled(ctx.cancel)
        {
            break;
        }
        let Some(point) = run_order(ctx, cfg, order_rem, &mut scratch, obs, clock)? else {
            continue;
        };
        if state.finish_order(ctx, point, scratch.ranked.len(), clock)? {
            break;
        }
    }

    Ok(())
}

fn run_lock_fixing_observed(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    lp_policy: &policy::LpBridgePolicy,
    opts: LockFixingSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
    obs: &mut impl LockFixingObserver,
) -> Result<LockFixingSuiteResult, heur::HeurError> {
    let total_sub_ticks = opts.frame_budget_sub_ticks;
    let budget = adapter_budget::FrameBudget {
        start_sub_ticks: clock.spent_sub_ticks(),
        total_sub_ticks,
        split: adapter_budget::split_inline_frame_budget(
            km,
            lp_policy,
            total_sub_ticks,
            opts.defer_completion,
        ),
    };
    let target = CompletionTarget::new(
        heur::CandidateSource::Rounding,
        Some(heur::RuleFamily::LockFixing),
        opts.defer_completion,
        opts.active_slot,
    );
    let Some(Some(ready)) =
        prepare_completion_context(km, st_opt, target, cancel, clock).into_partial()
    else {
        return Ok(LockFixingSuiteResult::default());
    };
    let st = &*ready.st;
    let metrics = ranking::compute_order_metrics(km, opts.active_slot, clock);
    if clock.is_frame_expired() {
        return Ok(LockFixingSuiteResult::default());
    }
    let pass_cost = setup::initial_propagation_cap_sub_ticks(clock, km);
    let setup::BaseState::Ready(base) = setup::base_propagation(
        setup::BaseRequest {
            km,
            st,
            shared_model: opts.shared_model,
            root_prop: opts.root_prop,
            local_boxes: opts.local_boxes,
            active_slot: opts.active_slot,
            built_trail: None,
            first_run: setup::FirstRun::Capped(pass_cost),
        },
        clock,
    )?
    else {
        return Ok(LockFixingSuiteResult::default());
    };

    let mut state = LockFixingState::default();
    // Evaluate the 5 standard box corners (lower, upper, midpoint, obj-min, obj-max)
    // and run an unwidened exact interval sweep (plus widened completion check on mixed
    // models) before entering the 5 propagation fixing orders.
    let init_sweep_ctx = sweep_pass::InitSweepCtx {
        km,
        st,
        metrics: &metrics,
        base_boxes: base.trail.boxes(),
        lp_policy,
        target,
        budget,
    };
    if let Some(early) = sweep_pass::run_initial_sweep_pass(
        &init_sweep_ctx,
        &mut state.best_partial,
        &mut state.found,
        cancel,
        clock,
    )? {
        return Ok(early);
    }

    if !clock.is_frame_expired() {
        let ctx = LockFixingCtx {
            km,
            st,
            lp_policy,
            target,
            level_id: ready.level_id,
            metrics: &metrics,
            base_trail: &base.trail,
            base_settled: base.settled,
            base_prop_mark: base.prop.mark(),
            pass_cost,
            budget,
            cancel,
        };
        run_orders(&ctx, base.prop, &mut state, obs, clock)?;
    }
    if state.found.is_empty()
        && !clock::CancelToken::any_cancelled(cancel)
        && let Some((_, partial_vals)) = &state.best_partial
    {
        let outcome =
            skeleton::complete_or_defer_i64(km, partial_vals, lp_policy, target, cancel, clock)?;
        state.found.record(outcome, clock);
    }

    Ok(state.into_result())
}
