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

use milp_core::{clock, domain, problem};
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::policy;

use crate::heur::adapter_budget::split_mixed_integer_frame_budget;
use crate::heur::{self, interval_sweep, row_eval, verify};

/// Result returned by [`run_lock_fixing`] providing either a verified complete
/// incumbent or the best repaired integer coordinate seed for downstream
/// local search.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum LockFixingOutcome {
    /// Verified primal candidate accepted by exact model checkers.
    Candidate(heur::PrimalCandidate),
    /// Best partial integer assignment vector (containing fewer residual
    /// violations than initial seeds) ready for downstream repair.
    Partial(Vec<i64>),
    /// Partial integer assignment alongside fixed `(column, value)` pairs and
    /// free integer count when at least half of free integers were fixed.
    PartialFixing {
        /// Repaired or deepest integer coordinate vector.
        seed: Vec<i64>,
        /// Free integer `(column, value)` fixings deduced during propagation.
        fixed: Vec<(problem::column::Id, i64)>,
        /// Total free integer columns available before fixing.
        free_integers: usize,
    },
    /// Heuristic aborted on budget, conflict, or cancellation with no seed.
    Unsolved,
}

pub(crate) struct LockFixingSuiteOpts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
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
enum FixingOrder {
    LockScore,
    CoupledSlack,
    DegreeFirst,
    ObjectiveWeighted,
    TightRowDegree,
}

#[derive(Clone, Copy, Debug)]
enum PrefRule {
    LocksThenCost,
    PullThenLocks,
    CostEnd,
    LocksThenPull,
}

#[derive(Clone, Copy, Debug)]
struct OrderConfig {
    order: FixingOrder,
    pref: PrefRule,
}

const ORDER_CONFIGS: [OrderConfig; 5] = [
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

struct PropFrame {
    pos: usize,
    fixed_before: usize,
    col: problem::column::Id,
    side: domain::Side,
    val: i64,
    trail_mark: trail::TrailMark,
    prop_mark: propagation::Checkpoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PushOutcome {
    Ok,
    Conflict,
    BudgetExpired,
}

struct OrderMetrics {
    obj_coeffs: Vec<i64>,
    unweighted_deg: Vec<u64>,
    row_deg: Vec<u64>,
    coupling_deg: Vec<u64>,
    slack_score: Vec<u64>,
    span_score: Vec<u64>,
    pull: Vec<i128>,
    has_nonzero_int_cost: bool,
}

/// Runs multi-order lock/degree/tight-row propagation fixing with initial
/// interval sweep and bounded chronological backtracking strictly within
/// `clock`'s active frame budget.
pub fn run_lock_fixing(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<LockFixingOutcome, heur::HeurError> {
    run_lock_fixing_in_frame(km, st_opt, lp_policy, None, cancel, clock)
}

/// Runs [`run_lock_fixing`] with an explicit local rule frame budget used to
/// reserve continuous LP completion headroom on mixed-integer models.
pub(crate) fn run_lock_fixing_in_frame(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    lp_policy: &policy::LpBridgePolicy,
    frame_budget_sub_ticks: Option<u64>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<LockFixingOutcome, heur::HeurError> {
    let opts = LockFixingSuiteOpts {
        shared_model: None,
        local_boxes: None,
        frame_budget_sub_ticks,
        defer_completion: false,
        active_slot: 0,
    };
    let res = run_lock_fixing_in_suite(km, st_opt, lp_policy, opts, cancel, clock)?;
    if let Some(cand) = res.candidate {
        return Ok(LockFixingOutcome::Candidate(cand));
    }
    if let Some(seed) = res.partial {
        if res.free_integers > 0 && res.fixed.len().saturating_mul(2) >= res.free_integers {
            return Ok(LockFixingOutcome::PartialFixing {
                seed,
                fixed: res.fixed,
                free_integers: res.free_integers,
            });
        }
        return Ok(LockFixingOutcome::Partial(seed));
    }

    Ok(LockFixingOutcome::Unsolved)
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

fn run_lock_fixing_observed(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    lp_policy: &policy::LpBridgePolicy,
    opts: LockFixingSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
    obs: &mut impl LockFixingObserver,
) -> Result<LockFixingSuiteResult, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(LockFixingSuiteResult::default());
    }

    let frame_start = clock.spent_sub_ticks();
    let frame_budget_sub_ticks = opts.frame_budget_sub_ticks;
    let mixed_split = (!opts.defer_completion)
        .then(|| split_mixed_integer_frame_budget(km, lp_policy, frame_budget_sub_ticks))
        .flatten();
    let rule = Some(heur::RuleFamily::LockFixing);
    let target = verify::CompletionTarget::new(
        heur::CandidateSource::Rounding,
        rule,
        opts.defer_completion,
        opts.active_slot,
    );
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(LockFixingSuiteResult::default());
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(LockFixingSuiteResult::default());
    }

    let metrics = compute_order_metrics(km, opts.active_slot, clock);
    if clock.is_frame_expired() {
        return Ok(LockFixingSuiteResult::default());
    }
    if !verify::setup_fits_frame(
        clock,
        verify::propagation_setup_ops(km, opts.shared_model, opts.local_boxes),
    ) {
        return Ok(LockFixingSuiteResult::default());
    }
    let km_arc = verify::shared_or_cloned_model(km, opts.shared_model, clock);
    let mut base_prop = propagation::Propagation::new(Arc::clone(&km_arc));
    clock.record(clock::CounterFamily::Scan, base_prop.setup_ops());
    let Some(mut base_trail) = verify::trail_from_model_and_boxes(km, opts.local_boxes) else {
        return Ok(LockFixingSuiteResult::default());
    };
    clock.record(
        clock::CounterFamily::Scan,
        verify::trail_setup_ops(km, opts.local_boxes),
    );
    let level_id = km
        .levels()
        .get(opts.active_slot)
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let init_prop_cap = verify::initial_propagation_cap_sub_ticks(clock, km);
    let initial_prop_ok = {
        let mut pframe = clock.push_frame_sub_ticks(init_prop_cap.max(1));
        let out = base_prop.propagate(&mut base_trail, st, level_id, None, pframe.clock_mut());
        let _ = pframe.finish();
        match out {
            propagation::PropagateOutcome::Consistent { .. } => true,
            propagation::PropagateOutcome::BudgetExpired { .. } => {
                if !verify::setup_fits_frame(
                    clock,
                    verify::propagation_setup_ops(km, Some(&km_arc), opts.local_boxes),
                ) {
                    return Ok(LockFixingSuiteResult::default());
                }
                let Some(fresh) = verify::trail_from_model_and_boxes(km, opts.local_boxes) else {
                    return Ok(LockFixingSuiteResult::default());
                };
                clock.record(
                    clock::CounterFamily::Scan,
                    verify::trail_setup_ops(km, opts.local_boxes),
                );
                base_trail = fresh;
                base_prop = propagation::Propagation::new(Arc::clone(&km_arc));
                clock.record(clock::CounterFamily::Scan, base_prop.setup_ops());
                false
            }
            propagation::PropagateOutcome::Conflict { .. } => {
                return Ok(LockFixingSuiteResult::default());
            }
        }
    };

    struct PartialFixingSnapshot {
        viol_rank: usize,
        inv_fixed: usize,
        seed: Vec<i64>,
        fixed: Vec<(problem::column::Id, i64)>,
        free_integers: usize,
    }

    let mut best_partial: Option<(usize, Vec<i64>)> = None;
    let mut best_partial_fixing: Option<PartialFixingSnapshot> = None;
    let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();

    // Evaluate the 5 standard box corners (lower, upper, midpoint, obj-min, obj-max)
    // and run an unwidened exact interval sweep (plus widened completion check on mixed
    // models) before entering the 5 propagation fixing orders.
    let init_sweep_rem = mixed_split
        .map(|(cap, _)| cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start)));
    if !clock.is_frame_expired()
        && init_sweep_rem != Some(0)
        && frame_budget_sub_ticks.is_none_or(|fb| fb >= 4)
        && !clock::CancelToken::any_cancelled(cancel)
    {
        let nnz = u64::try_from(km.total_nnz().max(1)).unwrap_or(1);
        let raw_sweep_cap =
            clock::DetClock::work_units_to_sub_ticks(nnz.saturating_mul(4).max(1_024));
        let frame_capped_sweep =
            frame_budget_sub_ticks.map_or(raw_sweep_cap, |fb| raw_sweep_cap.min(fb / 4));
        let sweep_cap =
            init_sweep_rem.map_or(frame_capped_sweep, |rem| frame_capped_sweep.min(rem).max(1));
        let mut sweep_frame = clock.push_frame_sub_ticks(sweep_cap);
        let has_continuous = verify::has_continuous_columns(km);
        let mut swept_sat_vals: Option<Vec<i64>> = None;

        let mut best_corner = evaluate_five_box_corners(
            km,
            st,
            &metrics.obj_coeffs,
            base_trail.boxes(),
            &mut sweep_frame,
        );
        let unwidened_sat = if !sweep_frame.is_expired()
            && let Some(mut inc) =
                row_eval::IncrementalRows::from_model(km, &best_corner, &mut sweep_frame)
        {
            if !inc.is_all_satisfied() {
                let _ = interval_sweep::sweep_in_place(
                    km,
                    base_trail.boxes(),
                    &mut best_corner,
                    &mut inc,
                    &metrics.obj_coeffs,
                    2,
                    &mut sweep_frame,
                );
            }
            let viol = inc.total_violated();
            if viol > 0 && best_partial.as_ref().is_none_or(|(bv, _)| viol < *bv) {
                best_partial = Some((viol, best_corner.clone()));
            }
            inc.is_all_satisfied()
        } else {
            false
        };
        if unwidened_sat {
            swept_sat_vals = Some(best_corner.clone());
        } else if !sweep_frame.is_expired() && has_continuous {
            let mut widened_vals = best_corner;
            if let Some(mut inc) = row_eval::IncrementalRows::from_model_widened_continuous(
                km,
                &widened_vals,
                &mut sweep_frame,
            ) {
                if !inc.is_all_satisfied() {
                    let _ = interval_sweep::sweep_in_place(
                        km,
                        base_trail.boxes(),
                        &mut widened_vals,
                        &mut inc,
                        &metrics.obj_coeffs,
                        2,
                        &mut sweep_frame,
                    );
                }
                let viol = inc.total_violated();
                if viol > 0 && best_partial.as_ref().is_none_or(|(bv, _)| viol < *bv) {
                    best_partial = Some((viol, widened_vals.clone()));
                }
                if inc.is_all_satisfied() {
                    swept_sat_vals = Some(widened_vals);
                }
            }
        }
        let _ = sweep_frame.finish();

        if let Some(sat_vals) = swept_sat_vals {
            match verify::complete_or_defer_i64(km, &sat_vals, lp_policy, target, cancel, clock)? {
                verify::RuleOutcome::Candidate(cand) => {
                    return Ok(LockFixingSuiteResult {
                        candidate: Some(cand),
                        ..LockFixingSuiteResult::default()
                    });
                }
                verify::RuleOutcome::PendingSkeletons(list) => {
                    for skel in list {
                        verify::push_unique_skeleton(&mut skeletons, skel, clock);
                    }
                }
                verify::RuleOutcome::None => {}
            }
        }
    }

    let mut prop = base_prop;
    let base_prop_mark = prop.mark();
    let mut guard_tracker = GuardCoverTracker::build(km, st, clock);
    if clock.is_frame_expired() {
        return Ok(LockFixingSuiteResult::default());
    }
    let mut best_cand: Option<heur::PrimalCandidate> = None;
    // Priced cost of one complete fixing pass.
    let pass_cost = verify::initial_propagation_cap_sub_ticks(clock, km);
    let mut fix_counter = FixCounter {
        stamp: vec![0; ncols],
        generation: 0,
    };
    clock.record(clock::CounterFamily::Scan, usize_ops(ncols));
    let active_orders = ORDER_CONFIGS.into_iter().filter(|cfg| {
        !matches!(cfg.order, FixingOrder::ObjectiveWeighted) || metrics.has_nonzero_int_cost
    });
    let total_search_cap = mixed_split.map(|(cap, _)| cap).or(frame_budget_sub_ticks);

    for cfg in active_orders {
        let order_rem = total_search_cap
            .map(|cap| cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start)));
        if clock.is_frame_expired()
            || order_rem == Some(0)
            || clock::CancelToken::any_cancelled(cancel)
        {
            break;
        }

        let mut ranked = rank_free_integers(km, st, &base_trail, &metrics, cfg.order, clock);
        if ranked.is_empty() || clock.is_frame_expired() {
            continue;
        }
        let mut pos_of_col = vec![usize::MAX; ncols];
        for (idx, &c) in ranked.iter().enumerate() {
            if let Some(slot) = pos_of_col.get_mut(c) {
                *slot = idx;
            }
        }

        prop.rollback_to(base_prop_mark);
        // Undoing the previous order is stage work, not this order's propagation.
        prop.record_pending_work(clock);
        let mut cur_trail = base_trail.clone();
        let guard_ops = guard_tracker.reset_and_sync(&cur_trail);
        let order_cap = order_budget_cap(order_rem, pass_cost);
        let prop_budget_sub_ticks = order_cap;
        let backtrack_budget_sub_ticks = (prop_budget_sub_ticks / 16).max(1);
        obs.on_order_start(ranked.len(), backtrack_budget_sub_ticks);
        let mut prop_spent_sub_ticks = 0_u64;
        let mut backtrack_spent_sub_ticks = 0_u64;
        let mut in_backtrack_revisit = false;
        let mut prop_active = initial_prop_ok;

        let mut stack: Vec<PropFrame> = Vec::new();
        let mut backtracks = 0_usize;
        let mut cur_fixed = 0_usize;
        let mut deepest_fixed = 0_usize;
        let mut pos = 0_usize;
        let mut deepest_pos = 0_usize;
        // Deepest-state boxes are copied only when a backtrack drops below their mark.
        let mut deepest_mark = cur_trail.mark();
        let mut deepest_boxes: Option<Vec<trail::ColBox>> = None;
        // Per-order setup: the dense position map (`ncols` fill plus one store per
        // ranked column), the trail copy, and the guard reset.
        let ncols_ops = u64::try_from(ncols).unwrap_or(u64::MAX);
        clock.record(
            clock::CounterFamily::Scan,
            ncols_ops
                .saturating_add(u64::try_from(ranked.len()).unwrap_or(u64::MAX))
                .saturating_add(verify::trail_clone_ops(&base_trail))
                .saturating_add(guard_ops),
        );

        {
            let mut order_frame = clock.push_frame_sub_ticks(order_cap);
            let o_clk = order_frame.clock_mut();

            while pos < ranked.len() {
                if o_clk.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                    break;
                }
                if pos > deepest_pos {
                    deepest_pos = pos;
                    deepest_mark = cur_trail.mark();
                    deepest_boxes = None;
                    in_backtrack_revisit = false;
                }

                guard_tracker.sync_from_trail(&cur_trail, o_clk);
                let mut forced_enable_val: Option<i64> = None;
                if let Some(&cur_c) = ranked.get(pos)
                    && guard_tracker.is_hub(cur_c)
                    && guard_tracker.uncovered_rows > 0
                    && let Some((best_pos, enable_val)) =
                        guard_tracker.pick_best_guard(&pos_of_col, pos, &cur_trail, km, o_clk)
                {
                    if best_pos != pos
                        && let (Some(&c_a), Some(&c_b)) = (ranked.get(pos), ranked.get(best_pos))
                    {
                        ranked.swap(pos, best_pos);
                        if let Some(pa) = pos_of_col.get_mut(c_a) {
                            *pa = best_pos;
                        }
                        if let Some(pb) = pos_of_col.get_mut(c_b) {
                            *pb = pos;
                        }
                        obs.on_swap(pos, best_pos);
                    }
                    forced_enable_val = Some(enable_val);
                }

                let Some(&col) = ranked.get(pos) else {
                    break;
                };
                let Some(spec) = km.columns().get(col) else {
                    obs.on_attempted(pos);
                    pos = pos.saturating_add(1);
                    continue;
                };
                let Some(cbox) = cur_trail.box_of(spec.id) else {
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
                        && deepest_fixed.saturating_mul(2) < ranked.len())
                    || backtracks > 0
                        && projected_overrun(
                            prop_spent_sub_ticks,
                            deepest_fixed,
                            ranked.len(),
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
                    choose_decision(&cbox, spec.id, obj_c, locks, pull_v, cfg.pref)
                };

                let trail_mark = cur_trail.mark();
                let trail_len = cur_trail.len();
                let prop_mark = prop.mark();
                let lit = trail::Literal::new(spec.id, side, val);
                let prop_before_step = prop_spent_sub_ticks;
                let mut step_ctx = PropStepCtx {
                    cur_trail: &mut cur_trail,
                    prop: &mut prop,
                    st,
                    level_id,
                    prop_budget_sub_ticks,
                    prop_spent_sub_ticks: &mut prop_spent_sub_ticks,
                    clock: o_clk,
                };
                let outcome = try_push_and_propagate(&mut step_ctx, lit, extra_lit);
                if in_backtrack_revisit {
                    backtrack_spent_sub_ticks = backtrack_spent_sub_ticks
                        .saturating_add(prop_spent_sub_ticks.saturating_sub(prop_before_step));
                    obs.on_revisit_step();
                }

                match outcome {
                    PushOutcome::Ok => {
                        let fixed_before = cur_fixed;
                        cur_fixed = cur_fixed.saturating_add(count_new_fixes(
                            &cur_trail,
                            trail_len,
                            &pos_of_col,
                            &mut fix_counter,
                            o_clk,
                        ));
                        deepest_fixed = deepest_fixed.max(cur_fixed);
                        if can_complement {
                            stack.push(PropFrame {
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
                    PushOutcome::BudgetExpired => {
                        cur_trail.rollback_to(trail_mark);
                        prop.rollback_to(prop_mark);
                        break;
                    }
                    PushOutcome::Conflict => {
                        cur_trail.rollback_to(trail_mark);
                        prop.rollback_to(prop_mark);

                        let cur_flipped = can_complement
                            && complement_literal(spec.id, side, val).is_some_and(|comp_lit| {
                                let f_tmark = cur_trail.mark();
                                let f_pmark = prop.mark();
                                let prop_before_flip = prop_spent_sub_ticks;
                                let mut flip_ctx = PropStepCtx {
                                    cur_trail: &mut cur_trail,
                                    prop: &mut prop,
                                    st,
                                    level_id,
                                    prop_budget_sub_ticks,
                                    prop_spent_sub_ticks: &mut prop_spent_sub_ticks,
                                    clock: o_clk,
                                };
                                let flip_out =
                                    try_push_and_propagate(&mut flip_ctx, comp_lit, None);
                                if in_backtrack_revisit {
                                    backtrack_spent_sub_ticks = backtrack_spent_sub_ticks
                                        .saturating_add(
                                            prop_spent_sub_ticks.saturating_sub(prop_before_flip),
                                        );
                                    obs.on_revisit_flip_step();
                                }
                                match flip_out {
                                    PushOutcome::Ok => {
                                        cur_fixed = cur_fixed.saturating_add(count_new_fixes(
                                            &cur_trail,
                                            trail_len,
                                            &pos_of_col,
                                            &mut fix_counter,
                                            o_clk,
                                        ));
                                        deepest_fixed = deepest_fixed.max(cur_fixed);
                                        true
                                    }
                                    PushOutcome::BudgetExpired => {
                                        cur_trail.rollback_to(f_tmark);
                                        prop.rollback_to(f_pmark);
                                        prop_active = false;
                                        false
                                    }
                                    PushOutcome::Conflict => {
                                        cur_trail.rollback_to(f_tmark);
                                        prop.rollback_to(f_pmark);
                                        false
                                    }
                                }
                            });

                        if cur_flipped {
                            continue;
                        }
                        if !prop_active {
                            break;
                        }
                        if prop_spent_sub_ticks >= prop_budget_sub_ticks
                            || backtrack_spent_sub_ticks >= backtrack_budget_sub_ticks
                            || (backtracks > 0
                                && projected_overrun(
                                    prop_spent_sub_ticks,
                                    deepest_fixed,
                                    ranked.len(),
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
                                cur_trail.rollback_to(deepest_mark);
                                deepest_boxes = Some(cur_trail.boxes().to_vec());
                                obs.on_snapshot_deepest();
                                o_clk.record(clock::CounterFamily::Scan, ncols_ops);
                            }
                            cur_trail.rollback_to(prev.trail_mark);
                            prop.rollback_to(prev.prop_mark);
                            obs.on_unwind_from(prev.pos);
                            cur_fixed = prev.fixed_before;
                            backtracks = backtracks.saturating_add(1);
                            if o_clk.is_frame_expired() || clock::CancelToken::any_cancelled(cancel)
                            {
                                break;
                            }
                            if let Some(comp_lit) =
                                complement_literal(prev.col, prev.side, prev.val)
                            {
                                let u_tmark = cur_trail.mark();
                                let u_len = cur_trail.len();
                                let u_pmark = prop.mark();
                                let prop_before_unwind = prop_spent_sub_ticks;
                                let mut unwind_ctx = PropStepCtx {
                                    cur_trail: &mut cur_trail,
                                    prop: &mut prop,
                                    st,
                                    level_id,
                                    prop_budget_sub_ticks,
                                    prop_spent_sub_ticks: &mut prop_spent_sub_ticks,
                                    clock: o_clk,
                                };
                                let unwind_out =
                                    try_push_and_propagate(&mut unwind_ctx, comp_lit, None);
                                backtrack_spent_sub_ticks = backtrack_spent_sub_ticks
                                    .saturating_add(
                                        prop_spent_sub_ticks.saturating_sub(prop_before_unwind),
                                    );
                                match unwind_out {
                                    PushOutcome::Ok => {
                                        cur_fixed = cur_fixed.saturating_add(count_new_fixes(
                                            &cur_trail,
                                            u_len,
                                            &pos_of_col,
                                            &mut fix_counter,
                                            o_clk,
                                        ));
                                        deepest_fixed = deepest_fixed.max(cur_fixed);
                                        obs.on_attempted(prev.pos);
                                        pos = prev.pos.saturating_add(1);
                                        in_backtrack_revisit = pos <= deepest_pos;
                                        unwound = true;
                                        break;
                                    }
                                    PushOutcome::BudgetExpired => {
                                        cur_trail.rollback_to(u_tmark);
                                        prop.rollback_to(u_pmark);
                                        prop_active = false;
                                        break;
                                    }
                                    PushOutcome::Conflict => {
                                        cur_trail.rollback_to(u_tmark);
                                        prop.rollback_to(u_pmark);
                                    }
                                }
                            }
                            if prop_spent_sub_ticks >= prop_budget_sub_ticks
                                || backtrack_spent_sub_ticks >= backtrack_budget_sub_ticks
                                || projected_overrun(
                                    prop_spent_sub_ticks,
                                    deepest_fixed,
                                    ranked.len(),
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

        let frame_stopped = clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel);

        let _ = prop_active;
        let use_deepest =
            deepest_boxes.is_some() && pos <= deepest_pos && cur_fixed <= deepest_fixed;
        obs.on_order_finish(
            backtracks,
            backtrack_spent_sub_ticks,
            use_deepest,
            deepest_pos,
            pos,
        );
        let eval_boxes = match deepest_boxes.as_deref() {
            Some(boxes) if use_deepest => boxes,
            _ => cur_trail.boxes(),
        };
        let free_integers = ranked.len();
        let mut fixed_pairs = Vec::new();
        for &col in &ranked {
            if let Some(spec) = km.columns().get(col)
                && let Some(cbox) = eval_boxes.get(col)
                && let Some(val) = cbox.fixed_value()
            {
                fixed_pairs.push((spec.id, val));
            }
        }
        let mut vals = seed_vals_from_boxes(km, st, &metrics.obj_coeffs, eval_boxes);
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(
                free_integers
                    .saturating_add(km.num_cols())
                    .div_ceil(8)
                    .max(1),
            )
            .unwrap_or(1),
        );

        let mut integer_ok = false;
        let mut sweep_viol: Option<usize> = None;
        let tail_sweep_rem = mixed_split.and_then(|(_, reserve)| {
            frame_budget_sub_ticks.map(|total| {
                let rem = total.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start));
                if opts.defer_completion {
                    rem
                } else {
                    rem.saturating_sub(reserve)
                }
            })
        });
        if !frame_stopped && tail_sweep_rem != Some(0) {
            let mut frame = clock.push_frame_sub_ticks(tail_sweep_rem.unwrap_or(u64::MAX / 4));
            if let Some(mut inc) =
                row_eval::IncrementalRows::from_model_widened_continuous(km, &vals, &mut frame)
            {
                if !inc.is_all_satisfied() {
                    let _ = interval_sweep::sweep_in_place(
                        km,
                        eval_boxes,
                        &mut vals,
                        &mut inc,
                        &metrics.obj_coeffs,
                        2,
                        &mut frame,
                    );
                }
                let viol = inc.total_violated();
                sweep_viol = Some(viol);
                integer_ok = inc.is_all_satisfied();
                let _ = frame.finish();

                if viol > 0 && best_partial.as_ref().is_none_or(|(bv, _)| viol < *bv) {
                    best_partial = Some((viol, vals.clone()));
                }
            } else {
                let _ = frame.finish();
            }
        }

        if free_integers > 0 && fixed_pairs.len().saturating_mul(2) >= free_integers {
            let viol_rank = sweep_viol.unwrap_or(usize::MAX);
            let inv_fixed = usize::MAX.saturating_sub(fixed_pairs.len());
            let better = best_partial_fixing
                .as_ref()
                .is_none_or(|best| (viol_rank, inv_fixed) < (best.viol_rank, best.inv_fixed));
            if better {
                best_partial_fixing = Some(PartialFixingSnapshot {
                    viol_rank,
                    inv_fixed,
                    seed: vals.clone(),
                    fixed: fixed_pairs,
                    free_integers,
                });
            }
        }

        if frame_stopped {
            if !clock::CancelToken::any_cancelled(cancel) {
                match try_emit_partial_or_repaired(
                    km,
                    &vals,
                    best_partial.as_ref().map(|(_, p)| p.as_slice()),
                    lp_policy,
                    target,
                    cancel,
                    clock,
                )? {
                    verify::RuleOutcome::Candidate(cand) => {
                        let better = best_cand
                            .as_ref()
                            .is_none_or(|prev| cand.objective < prev.objective);
                        if better {
                            best_cand = Some(cand);
                        }
                    }
                    verify::RuleOutcome::PendingSkeletons(list) => {
                        for skel in list {
                            verify::push_unique_skeleton(&mut skeletons, skel, clock);
                        }
                    }
                    verify::RuleOutcome::None => {}
                }
            }
            break;
        }

        if !integer_ok
            && !clock.is_frame_expired()
            && verify::has_continuous_columns(km)
            && verify::pure_integer_rows_satisfied(km, &vals, clock)
        {
            integer_ok = true;
        }

        if integer_ok {
            match verify::complete_or_defer_i64(km, &vals, lp_policy, target, cancel, clock)? {
                verify::RuleOutcome::Candidate(cand) => {
                    let better = best_cand
                        .as_ref()
                        .is_none_or(|prev| cand.objective < prev.objective);
                    if better {
                        best_cand = Some(cand);
                        break;
                    }
                }
                verify::RuleOutcome::PendingSkeletons(list) => {
                    for skel in list {
                        verify::push_unique_skeleton(&mut skeletons, skel, clock);
                    }
                }
                verify::RuleOutcome::None => {}
            }
        }
    }

    if best_cand.is_none()
        && skeletons.is_empty()
        && !clock::CancelToken::any_cancelled(cancel)
        && let Some((_, ref partial_vals)) = best_partial
    {
        match verify::complete_or_defer_i64(km, partial_vals, lp_policy, target, cancel, clock)? {
            verify::RuleOutcome::Candidate(cand) => best_cand = Some(cand),
            verify::RuleOutcome::PendingSkeletons(list) => {
                for skel in list {
                    verify::push_unique_skeleton(&mut skeletons, skel, clock);
                }
            }
            verify::RuleOutcome::None => {}
        }
    }

    let partial = best_partial
        .map(|(_, p)| p)
        .or_else(|| best_partial_fixing.as_ref().map(|best| best.seed.clone()));
    let (fixed, free_integers) =
        best_partial_fixing.map_or((Vec::new(), 0), |best| (best.fixed, best.free_integers));

    Ok(LockFixingSuiteResult {
        candidate: best_cand,
        skeletons,
        partial,
        fixed,
        free_integers,
    })
}

fn try_emit_partial_or_repaired(
    km: &model::Model,
    current_vals: &[i64],
    best_partial: Option<&[i64]>,
    lp_policy: &policy::LpBridgePolicy,
    target: verify::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    let first = verify::complete_or_defer_i64(km, current_vals, lp_policy, target, cancel, clock)?;
    if !matches!(first, verify::RuleOutcome::None) {
        return Ok(first);
    }
    if let Some(partial_vals) = best_partial
        && partial_vals != current_vals
    {
        return verify::complete_or_defer_i64(km, partial_vals, lp_policy, target, cancel, clock);
    }

    Ok(verify::RuleOutcome::None)
}

fn compute_order_metrics(
    km: &model::Model,
    active_slot: usize,
    clock: &mut clock::DetClock,
) -> OrderMetrics {
    let ncols = km.num_cols();
    let obj_coeffs = verify::objective_coeffs_i64_at(km, active_slot);
    let mut unweighted_deg = vec![0_u64; ncols];
    let mut row_deg = vec![0_u64; ncols];
    let mut coupling_deg = vec![0_u64; ncols];
    let mut slack_score = vec![0_u64; ncols];
    let mut direct_cover_wt = vec![0_u64; ncols];
    let mut span_score = vec![0_u64; ncols];
    let mut pull = vec![0_i128; ncols];
    // Dense objective vector plus seven dense `ncols` metric tables.
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, active_slot)
            .saturating_add(u64::try_from(ncols.saturating_mul(7)).unwrap_or(u64::MAX)),
    );

    let mut has_nonzero_int_cost = false;
    let mut col_ops = 0_usize;
    for (c, spec) in km.columns().iter().enumerate() {
        if (c & 63) == 0 && clock.is_frame_expired() {
            break;
        }
        col_ops = col_ops.saturating_add(1);
        if col_ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(col_ops).unwrap_or(u64::MAX),
            );
            col_ops = 0;
        }
        if spec.integrality == problem::column::Integrality::Integer
            && obj_coeffs.get(c).copied().unwrap_or(0) != 0
        {
            has_nonzero_int_cost = true;
        }
        let deg = km
            .col_linear_entries(spec.id)
            .len()
            .saturating_add(km.literal_indicator_slots(spec.id).len())
            .saturating_add(km.col_indicator_payload_entries(spec.id).len())
            .saturating_add(km.col_cardinality_slots(spec.id).len());
        if let Some(slot) = unweighted_deg.get_mut(c) {
            *slot = u64::try_from(deg).unwrap_or(u64::MAX);
        }
    }
    if col_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(col_ops).unwrap_or(u64::MAX),
        );
    }

    let mut two_var_rows: Vec<(usize, usize)> = Vec::new();
    let mut row_ops = 0_usize;
    for (r_slot, row) in km.linear_rows().iter().enumerate() {
        if clock.is_frame_expired() {
            break;
        }
        let (lo_r, hi_r) = row.range.bounds();
        let tight_wt: u64 = match (lo_r, hi_r) {
            (Some(l), Some(u)) if u.saturating_sub(l) <= 1 => 4,
            _ => 1,
        };
        let dir: i128 = match (lo_r, hi_r) {
            (Some(_), None) => 1,
            (None, Some(_)) => -1,
            (Some(l), Some(_)) if l > 0 => 1,
            (Some(_), Some(u)) if u < 0 => -1,
            _ => 0,
        };
        let terms = km.linear_terms(r_slot);
        let slack_wt = u64::try_from(1_000_usize.checked_div(terms.len().max(1)).unwrap_or(1))
            .unwrap_or(1)
            .saturating_mul(tight_wt);
        row_ops = row_ops.saturating_add(terms.len().max(1));
        if row_ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
            );
            row_ops = 0;
        }
        for term in terms {
            let slot_idx = term.column.slot();
            if let Some(cell) = row_deg.get_mut(slot_idx) {
                *cell = cell.saturating_add(tight_wt);
            }
            if let Some(scell) = slack_score.get_mut(slot_idx) {
                *scell = scell.saturating_add(slack_wt);
            }
            if dir != 0
                && let Some(pcell) = pull.get_mut(slot_idx)
            {
                *pcell = pcell.saturating_add(dir.saturating_mul(i128::from(term.coeff)));
            }
            if lo_r.is_some_and(|l| l > 0)
                && let Some(dcell) = direct_cover_wt.get_mut(slot_idx)
            {
                *dcell = dcell.saturating_add(slack_wt);
            }
        }
        if terms.len() == 2
            && let (Some(t0), Some(t1)) = (terms.first(), terms.get(1))
        {
            let s0 = t0.column.slot();
            let s1 = t1.column.slot();
            let d0 = unweighted_deg.get(s0).copied().unwrap_or(0);
            let d1 = unweighted_deg.get(s1).copied().unwrap_or(0);
            if let Some(c0) = coupling_deg.get_mut(s0) {
                *c0 = c0.saturating_add(d1.max(1));
            }
            if let Some(c1) = coupling_deg.get_mut(s1) {
                *c1 = c1.saturating_add(d0.max(1));
            }
            two_var_rows.push((s0, s1));
        }
    }
    if row_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
        );
        row_ops = 0;
    }

    for (idx, &(s0, s1)) in two_var_rows.iter().enumerate() {
        if (idx & 63) == 0 && clock.is_frame_expired() {
            break;
        }
        row_ops = row_ops.saturating_add(1);
        if row_ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
            );
            row_ops = 0;
        }
        let w0 = direct_cover_wt.get(s0).copied().unwrap_or(0);
        let w1 = direct_cover_wt.get(s1).copied().unwrap_or(0);
        if let Some(sp0) = span_score.get_mut(s0) {
            *sp0 = sp0.saturating_add(w1);
        }
        if let Some(sp1) = span_score.get_mut(s1) {
            *sp1 = sp1.saturating_add(w0);
        }
    }
    if row_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
        );
        row_ops = 0;
    }

    for (c_slot, card) in km.cardinalities().iter().enumerate() {
        if clock.is_frame_expired() {
            break;
        }
        let dir: i128 = match card.sense {
            problem::constraint::CardinalitySense::AtLeast
            | problem::constraint::CardinalitySense::Equal => 1,
            problem::constraint::CardinalitySense::AtMost => -1,
        };
        let cols_slice = km.cardinality_columns(c_slot);
        row_ops = row_ops.saturating_add(cols_slice.len().max(1));
        if row_ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
            );
            row_ops = 0;
        }
        let card_couple = u64::try_from(cols_slice.len().saturating_mul(4)).unwrap_or(u64::MAX);
        for &col in cols_slice {
            let slot_idx = col.slot();
            if let Some(cell) = row_deg.get_mut(slot_idx) {
                *cell = cell.saturating_add(4);
            }
            if let Some(ccell) = coupling_deg.get_mut(slot_idx) {
                *ccell = ccell.saturating_add(card_couple);
            }
            if let Some(scell) = slack_score.get_mut(slot_idx) {
                *scell = scell.saturating_add(2_000);
            }
            if let Some(pcell) = pull.get_mut(slot_idx) {
                *pcell = pcell.saturating_add(dir);
            }
        }
    }
    if row_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
        );
        row_ops = 0;
    }

    for (ind_slot, ind) in km.indicators().iter().enumerate() {
        if clock.is_frame_expired() {
            break;
        }
        let terms = km.indicator_terms(ind_slot);
        row_ops = row_ops.saturating_add(terms.len().saturating_add(1));
        if row_ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
            );
            row_ops = 0;
        }
        let ind_couple = u64::try_from(terms.len().saturating_mul(2).max(2)).unwrap_or(u64::MAX);
        if let Some(cell) = row_deg.get_mut(ind.literal.slot()) {
            *cell = cell.saturating_add(2);
        }
        if let Some(ccell) = coupling_deg.get_mut(ind.literal.slot()) {
            *ccell = ccell.saturating_add(ind_couple);
        }
        for term in terms {
            if let Some(cell) = row_deg.get_mut(term.column.slot()) {
                *cell = cell.saturating_add(1);
            }
            if let Some(ccell) = coupling_deg.get_mut(term.column.slot()) {
                *ccell = ccell.saturating_add(2);
            }
        }
    }
    if row_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
        );
    }

    OrderMetrics {
        obj_coeffs,
        unweighted_deg,
        row_deg,
        coupling_deg,
        slack_score,
        span_score,
        pull,
        has_nonzero_int_cost,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct RankKey {
    primary_inv: u64,
    span_inv: u64,
    coupling_inv: u64,
    slack_inv: u64,
    row_deg_inv: u64,
    locks_inv: u64,
    pull_abs_inv: u128,
    col_slot: usize,
}

fn rank_free_integers(
    km: &model::Model,
    st: &structure::Structure,
    base_trail: &trail::Trail,
    metrics: &OrderMetrics,
    order: FixingOrder,
    clock: &mut clock::DetClock,
) -> Vec<usize> {
    let mut ranked = Vec::new();
    let mut ops = 0_usize;
    for (c, spec) in km.columns().iter().enumerate() {
        if (c & 63) == 0 && clock.is_frame_expired() {
            break;
        }
        ops = ops.saturating_add(1);
        if ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(ops).unwrap_or(u64::MAX),
            );
            ops = 0;
        }
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        if !base_trail
            .box_of(spec.id)
            .is_some_and(|cbox| cbox.fixed_value().is_none())
        {
            continue;
        }
        let locks = st.locks.get(spec.id);
        let total_locks = u64::from(locks.down).saturating_add(u64::from(locks.up));
        let coupling = metrics.coupling_deg.get(c).copied().unwrap_or(0);
        let slack = metrics.slack_score.get(c).copied().unwrap_or(0);
        let span = metrics.span_score.get(c).copied().unwrap_or(0);
        let rdeg = metrics.row_deg.get(c).copied().unwrap_or(0);
        let udeg = metrics.unweighted_deg.get(c).copied().unwrap_or(0);
        let pull_abs = metrics.pull.get(c).copied().unwrap_or(0).unsigned_abs();
        let primary = match order {
            FixingOrder::LockScore => total_locks
                .saturating_mul(4)
                .saturating_add(u64::from(locks.down.abs_diff(locks.up))),
            FixingOrder::CoupledSlack => coupling
                .saturating_mul(4)
                .saturating_add(slack)
                .saturating_add(rdeg),
            FixingOrder::DegreeFirst => udeg,
            FixingOrder::ObjectiveWeighted => metrics
                .obj_coeffs
                .get(c)
                .copied()
                .unwrap_or(0)
                .unsigned_abs(),
            FixingOrder::TightRowDegree => rdeg,
        };

        ranked.push(RankKey {
            primary_inv: u64::MAX.saturating_sub(primary),
            span_inv: u64::MAX.saturating_sub(span),
            coupling_inv: u64::MAX.saturating_sub(coupling),
            slack_inv: u64::MAX.saturating_sub(slack),
            row_deg_inv: u64::MAX.saturating_sub(rdeg),
            locks_inv: u64::MAX.saturating_sub(total_locks),
            pull_abs_inv: u128::MAX.saturating_sub(pull_abs),
            col_slot: c,
        });
    }
    if ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(ops).unwrap_or(u64::MAX),
        );
    }

    ranked.sort_unstable();
    // Comparison sort (`len * ceil(log2 len)` key compares) plus the slot projection.
    let ranked_len = u64::try_from(ranked.len()).unwrap_or(u64::MAX);
    clock.record(
        clock::CounterFamily::Scan,
        ranked_len
            .saturating_mul(u64::from(usize::BITS - ranked.len().leading_zeros()))
            .saturating_add(ranked_len),
    );
    ranked.into_iter().map(|k| k.col_slot).collect()
}

fn choose_decision(
    cbox: &trail::ColBox,
    col_id: problem::column::Id,
    obj_c: i64,
    locks: structure::LockCounts,
    pull_v: i128,
    pref: PrefRule,
) -> (domain::Side, i64, Option<trail::Literal>, bool) {
    match (cbox.lower.finite(), cbox.upper.finite()) {
        (Some(lo), Some(hi)) => {
            let prefer_upper = match pref {
                PrefRule::CostEnd => obj_c < 0 || (obj_c == 0 && locks.up == 0 && locks.down > 0),
                PrefRule::LocksThenCost => {
                    locks.up < locks.down || (locks.up == locks.down && obj_c < 0)
                }
                PrefRule::PullThenLocks => {
                    obj_c < 0
                        || (obj_c == 0 && (pull_v > 0 || (pull_v == 0 && locks.up < locks.down)))
                }
                PrefRule::LocksThenPull => {
                    locks.up < locks.down
                        || (locks.up == locks.down && (obj_c < 0 || (obj_c == 0 && pull_v > 0)))
                }
            };
            if prefer_upper {
                (domain::Side::Lower, hi, None, true)
            } else {
                (domain::Side::Upper, lo, None, true)
            }
        }
        (Some(lo), None) => {
            let target = if lo <= 0 && (obj_c >= 0 || locks.down <= locks.up) {
                0
            } else {
                lo
            };
            if target == lo {
                (domain::Side::Upper, lo, None, true)
            } else {
                (
                    domain::Side::Upper,
                    target,
                    Some(trail::Literal::lower(col_id, target)),
                    false,
                )
            }
        }
        (None, Some(hi)) => {
            let target = if hi >= 0 && (obj_c <= 0 || locks.up <= locks.down) {
                0
            } else {
                hi
            };
            if target == hi {
                (domain::Side::Lower, hi, None, true)
            } else {
                (
                    domain::Side::Lower,
                    target,
                    Some(trail::Literal::upper(col_id, target)),
                    false,
                )
            }
        }
        (None, None) => (
            domain::Side::Upper,
            0,
            Some(trail::Literal::lower(col_id, 0)),
            false,
        ),
    }
}

fn complement_literal(
    col: problem::column::Id,
    tried_side: domain::Side,
    tried_val: i64,
) -> Option<trail::Literal> {
    match tried_side {
        domain::Side::Lower => tried_val
            .checked_sub(1)
            .map(|v| trail::Literal::upper(col, v)),
        domain::Side::Upper => tried_val
            .checked_add(1)
            .map(|v| trail::Literal::lower(col, v)),
    }
}

struct PropStepCtx<'a> {
    cur_trail: &'a mut trail::Trail,
    prop: &'a mut propagation::Propagation,
    st: &'a structure::Structure,
    level_id: problem::objective::LevelId,
    prop_budget_sub_ticks: u64,
    prop_spent_sub_ticks: &'a mut u64,
    clock: &'a mut clock::DetClock,
}

fn try_push_and_propagate(
    ctx: &mut PropStepCtx<'_>,
    lit: trail::Literal,
    extra_lit: Option<trail::Literal>,
) -> PushOutcome {
    if ctx.cur_trail.push_decision(lit) == Ok(trail::TightenOutcome::Conflict) {
        return PushOutcome::Conflict;
    }
    if let Some(extra) = extra_lit
        && ctx.cur_trail.propagate(extra, trail::TrailReason::Decision)
            == Ok(trail::TightenOutcome::Conflict)
    {
        return PushOutcome::Conflict;
    }
    let rem_prop = ctx
        .prop_budget_sub_ticks
        .saturating_sub(*ctx.prop_spent_sub_ticks);
    if rem_prop == 0 {
        return PushOutcome::BudgetExpired;
    }
    let mut pframe = ctx.clock.push_frame_sub_ticks(rem_prop);
    let prop_out = ctx.prop.propagate(
        ctx.cur_trail,
        ctx.st,
        ctx.level_id,
        None,
        pframe.clock_mut(),
    );
    *ctx.prop_spent_sub_ticks = ctx.prop_spent_sub_ticks.saturating_add(pframe.finish());
    match prop_out {
        propagation::PropagateOutcome::Consistent { .. } => PushOutcome::Ok,
        propagation::PropagateOutcome::Conflict { .. } => PushOutcome::Conflict,
        propagation::PropagateOutcome::BudgetExpired { .. } => PushOutcome::BudgetExpired,
    }
}

struct GuardCoverTracker {
    hub_enable_val: Vec<Option<i64>>,
    hub_rows: Vec<Vec<usize>>,
    hub_cols: Vec<usize>,
    row_covered: Vec<usize>,
    hub_active: Vec<bool>,
    uncovered_rows: usize,
    undo_log: Vec<(usize, usize)>,
    hub_undo: Vec<(usize, usize)>,
    base_entries_len: usize,
    synced_entries: usize,
}

impl GuardCoverTracker {
    fn build(km: &model::Model, st: &structure::Structure, clock: &mut clock::DetClock) -> Self {
        let ncols = km.num_cols();
        let cols = km.columns();
        let mut degs = vec![0_usize; ncols];
        let mut ops = 0_usize;
        for (c, spec) in cols.iter().enumerate() {
            if (c & 63) == 0 && clock.is_frame_expired() {
                break;
            }
            ops = ops.saturating_add(1);
            if ops >= 64 {
                clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(ops.div_ceil(16).max(1)).unwrap_or(1),
                );
                ops = 0;
            }
            if let Some(d) = degs.get_mut(c) {
                *d = km.col_linear_entries(spec.id).len();
            }
        }
        if ops > 0 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(ops.div_ceil(16).max(1)).unwrap_or(1),
            );
        }

        let mut col_guard: Vec<Option<(i64, usize, i64)>> = vec![None; ncols];
        let mut best_hub_deg = vec![0_usize; ncols];
        let mut batch_ops = 0_usize;

        let mut register_guard = |x_col: usize, x_en: i64, u_col: usize, u_en: i64| {
            let u_deg = degs.get(u_col).copied().unwrap_or(0);
            if u_deg > best_hub_deg.get(x_col).copied().unwrap_or(0)
                && let Some(bd) = best_hub_deg.get_mut(x_col)
                && let Some(slot) = col_guard.get_mut(x_col)
            {
                *bd = u_deg;
                *slot = Some((x_en, u_col, u_en));
            }
        };

        for (idx, clq) in st.cliques.records().iter().enumerate() {
            if (idx & 63) == 0 && clock.is_frame_expired() {
                break;
            }
            batch_ops = batch_ops.saturating_add(1);
            if batch_ops >= 64 {
                clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(batch_ops.div_ceil(8).max(1)).unwrap_or(1),
                );
                batch_ops = 0;
            }
            if clq.members.len() != 2 {
                continue;
            }
            let (Some(m0), Some(m1)) = (clq.members.first(), clq.members.get(1)) else {
                continue;
            };
            let c0 = m0.column.slot();
            let c1 = m1.column.slot();
            let d0 = degs.get(c0).copied().unwrap_or(0);
            let d1 = degs.get(c1).copied().unwrap_or(0);
            let pol_val = |pol: structure::BinaryPolarity| match pol {
                structure::BinaryPolarity::Zero => 0_i64,
                structure::BinaryPolarity::One => 1_i64,
            };
            if d1 > d0 {
                register_guard(c0, pol_val(m0.polarity), c1, pol_val(m1.polarity.negated()));
            } else if d0 > d1 {
                register_guard(c1, pol_val(m1.polarity), c0, pol_val(m0.polarity.negated()));
            }
        }

        for (idx, edge) in st.implications.edges().iter().enumerate() {
            if (idx & 63) == 0 && clock.is_frame_expired() {
                break;
            }
            batch_ops = batch_ops.saturating_add(1);
            if batch_ops >= 64 {
                clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(batch_ops.div_ceil(8).max(1)).unwrap_or(1),
                );
                batch_ops = 0;
            }
            let x_col = edge.trigger.column.slot();
            let u_col = edge.implied.column.slot();
            if x_col == u_col
                || !cols.get(x_col).is_some_and(|s| s.binary)
                || !cols.get(u_col).is_some_and(|s| s.binary)
            {
                continue;
            }
            let dx = degs.get(x_col).copied().unwrap_or(0);
            let du = degs.get(u_col).copied().unwrap_or(0);
            if du <= dx {
                continue;
            }
            let x_en = match (edge.trigger.side, edge.trigger.value) {
                (domain::Side::Lower, 1) => 1_i64,
                (domain::Side::Upper, 0) => 0_i64,
                _ => continue,
            };
            let u_en = match (edge.implied.side, edge.implied.value) {
                (domain::Side::Lower, 1) => 1_i64,
                (domain::Side::Upper, 0) => 0_i64,
                _ => continue,
            };
            register_guard(x_col, x_en, u_col, u_en);
        }
        if batch_ops > 0 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(batch_ops.div_ceil(8).max(1)).unwrap_or(1),
            );
            batch_ops = 0;
        }

        let mut hub_enable_val: Vec<Option<i64>> = vec![None; ncols];
        let mut hub_rows: Vec<Vec<usize>> = vec![Vec::new(); ncols];
        let mut row_to_tracked = vec![usize::MAX; km.num_linear()];
        let mut num_tracked = 0_usize;

        for (x_col, guard_opt) in col_guard.iter().enumerate() {
            if clock.is_frame_expired() {
                break;
            }
            let Some((x_en, u_col, u_en)) = *guard_opt else {
                continue;
            };
            let Some(x_spec) = cols.get(x_col) else {
                continue;
            };
            let entries = km.col_linear_entries(x_spec.id);
            batch_ops = batch_ops.saturating_add(entries.len().max(1));
            for entry in entries {
                let pushes_up = (entry.coeff > 0 && x_en == 1) || (entry.coeff < 0 && x_en == 0);
                if !pushes_up {
                    continue;
                }
                let Some(row) = km.linear_rows().get(entry.row_slot) else {
                    continue;
                };
                let (lo_r, _) = row.range.bounds();
                if !lo_r.is_some_and(|l| l > 0) {
                    continue;
                }
                let existing = hub_enable_val.get(u_col).copied().flatten();
                if existing.is_some_and(|v| v != u_en) {
                    continue;
                }
                if existing.is_none()
                    && let Some(slot) = hub_enable_val.get_mut(u_col)
                {
                    *slot = Some(u_en);
                }
                let tr = match row_to_tracked.get_mut(entry.row_slot) {
                    Some(slot) if *slot != usize::MAX => *slot,
                    Some(slot) => {
                        let id = num_tracked;
                        num_tracked = num_tracked.saturating_add(1);
                        *slot = id;
                        id
                    }
                    None => continue,
                };
                if let Some(list) = hub_rows.get_mut(u_col) {
                    list.push(tr);
                }
            }
            if batch_ops >= 64 {
                clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(batch_ops.div_ceil(8).max(1)).unwrap_or(1),
                );
                batch_ops = 0;
            }
        }
        if batch_ops > 0 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(batch_ops.div_ceil(8).max(1)).unwrap_or(1),
            );
            batch_ops = 0;
        }

        let mut hub_cols = Vec::new();
        for (u, list) in hub_rows.iter_mut().enumerate() {
            if clock.is_frame_expired() {
                list.clear();
                if let Some(ev) = hub_enable_val.get_mut(u) {
                    *ev = None;
                }
                continue;
            }
            let list_len = list.len();
            if list_len > 1 {
                let lg = usize::try_from(usize::BITS.saturating_sub(list_len.leading_zeros()))
                    .unwrap_or(1)
                    .max(1);
                batch_ops = batch_ops.saturating_add(list_len.saturating_mul(lg));
                list.sort_unstable();
                list.dedup();
            } else {
                batch_ops = batch_ops.saturating_add(1);
            }
            if list.len() < 2 {
                list.clear();
                if let Some(ev) = hub_enable_val.get_mut(u) {
                    *ev = None;
                }
            } else {
                hub_cols.push(u);
                batch_ops = batch_ops.saturating_add(list.len());
            }
            if batch_ops >= 64 {
                clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(batch_ops.div_ceil(8).max(1)).unwrap_or(1),
                );
                batch_ops = 0;
            }
        }
        if batch_ops > 0 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(batch_ops.div_ceil(8).max(1)).unwrap_or(1),
            );
        }

        Self {
            hub_enable_val,
            hub_rows,
            hub_cols,
            row_covered: vec![0; num_tracked],
            hub_active: vec![false; ncols],
            uncovered_rows: num_tracked,
            undo_log: Vec::new(),
            hub_undo: Vec::new(),
            base_entries_len: 0,
            synced_entries: 0,
        }
    }

    fn is_hub(&self, col: usize) -> bool {
        self.hub_enable_val.get(col).copied().flatten().is_some()
    }

    /// Resets coverage to `base_trail` and returns the elements touched: both dense
    /// tables cleared, one per hub column inspected, and one per hub row re-covered.
    fn reset_and_sync(&mut self, base_trail: &trail::Trail) -> u64 {
        let mut touched = self
            .row_covered
            .len()
            .saturating_add(self.hub_active.len())
            .saturating_add(self.hub_cols.len());
        self.row_covered.fill(0);
        self.hub_active.fill(false);
        self.uncovered_rows = self.row_covered.len();
        self.undo_log.clear();
        self.hub_undo.clear();
        self.base_entries_len = base_trail.entries().len();
        self.synced_entries = self.base_entries_len;

        for &u in &self.hub_cols {
            let Some(ev) = self.hub_enable_val.get(u).copied().flatten() else {
                continue;
            };
            let fixed_en = base_trail
                .boxes()
                .get(u)
                .copied()
                .and_then(trail::ColBox::fixed_value)
                == Some(ev);
            if fixed_en {
                if let Some(ha) = self.hub_active.get_mut(u) {
                    *ha = true;
                }
                if let Some(rows) = self.hub_rows.get(u) {
                    touched = touched.saturating_add(rows.len());
                    for &tr in rows {
                        if let Some(cnt) = self.row_covered.get_mut(tr) {
                            if *cnt == 0 {
                                self.uncovered_rows = self.uncovered_rows.saturating_sub(1);
                            }
                            *cnt = cnt.saturating_add(1);
                        }
                    }
                }
            }
        }

        u64::try_from(touched).unwrap_or(u64::MAX)
    }

    fn sync_from_trail(&mut self, cur_trail: &trail::Trail, clock: &mut clock::DetClock) {
        if self.hub_cols.is_empty() {
            return;
        }
        let entries = cur_trail.entries();
        let mut ops = 1_usize;
        if entries.len() < self.synced_entries {
            let target = entries.len().max(self.base_entries_len);
            while let Some(&(e_idx, tr)) = self.undo_log.last() {
                if e_idx < target {
                    break;
                }
                self.undo_log.pop();
                ops = ops.saturating_add(1);
                if let Some(cnt) = self.row_covered.get_mut(tr) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        self.uncovered_rows = self.uncovered_rows.saturating_add(1);
                    }
                }
            }
            while let Some(&(e_idx, u)) = self.hub_undo.last() {
                if e_idx < target {
                    break;
                }
                self.hub_undo.pop();
                ops = ops.saturating_add(1);
                if let Some(ha) = self.hub_active.get_mut(u) {
                    *ha = false;
                }
            }
            self.synced_entries = target;
        }

        for e_idx in self.synced_entries..entries.len() {
            ops = ops.saturating_add(1);
            let Some(entry) = entries.get(e_idx) else {
                continue;
            };
            let u = entry.column.slot();
            let Some(ev) = self.hub_enable_val.get(u).copied().flatten() else {
                continue;
            };
            if self.hub_active.get(u).copied().unwrap_or(false) {
                continue;
            }
            let is_enabled =
                cur_trail.box_of(entry.column).and_then(|b| b.fixed_value()) == Some(ev);
            if is_enabled {
                if let Some(ha) = self.hub_active.get_mut(u) {
                    *ha = true;
                }
                self.hub_undo.push((e_idx, u));
                if let Some(rows) = self.hub_rows.get(u) {
                    ops = ops.saturating_add(rows.len());
                    for &tr in rows {
                        if let Some(cnt) = self.row_covered.get_mut(tr) {
                            if *cnt == 0 {
                                self.uncovered_rows = self.uncovered_rows.saturating_sub(1);
                            }
                            *cnt = cnt.saturating_add(1);
                            self.undo_log.push((e_idx, tr));
                        }
                    }
                }
            }
        }
        self.synced_entries = entries.len();
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
        );
    }

    fn pick_best_guard(
        &self,
        pos_of_col: &[usize],
        min_pos: usize,
        cur_trail: &trail::Trail,
        km: &model::Model,
        clock: &mut clock::DetClock,
    ) -> Option<(usize, i64)> {
        if self.uncovered_rows == 0 || self.hub_cols.is_empty() {
            return None;
        }
        let mut best: Option<(usize, usize, i64)> = None;
        let mut ops = 0_usize;

        for &u in &self.hub_cols {
            let Some(&u_pos) = pos_of_col.get(u) else {
                continue;
            };
            if u_pos < min_pos {
                continue;
            }
            let Some(ev) = self.hub_enable_val.get(u).copied().flatten() else {
                continue;
            };
            let Some(spec) = km.columns().get(u) else {
                continue;
            };
            let Some(cbox) = cur_trail.box_of(spec.id) else {
                continue;
            };
            let (lo, hi) = verify::box_bounds_i64(&cbox);
            if lo >= hi || !verify::in_endpoint_box_i64(cbox.lower, cbox.upper, ev) {
                continue;
            }
            let rows = self.hub_rows.get(u).map_or(&[][..], Vec::as_slice);
            ops = ops.saturating_add(rows.len());
            let cov = rows
                .iter()
                .filter(|&&tr| self.row_covered.get(tr).copied().unwrap_or(1) == 0)
                .count();
            if cov > 0
                && best.is_none_or(|(best_cov, best_pos, _)| {
                    cov > best_cov || (cov == best_cov && u_pos < best_pos)
                })
            {
                best = Some((cov, u_pos, ev));
            }
        }
        clock.record(
            clock::CounterFamily::Polish,
            u64::try_from(ops.div_ceil(16).max(1)).unwrap_or(1),
        );

        best.map(|(_, pos, ev)| (pos, ev))
    }
}

/// Per-column stamps of the last [`count_new_fixes`] call that counted the column.
struct FixCounter {
    stamp: Vec<u64>,
    generation: u64,
}

/// Counts the ranked columns fixed by trail entries from `from_len` on, charging one Scan op
/// per entry. A column tightened there was open before, so stamps only drop duplicates.
fn count_new_fixes(
    cur_trail: &trail::Trail,
    from_len: usize,
    pos_of_col: &[usize],
    counter: &mut FixCounter,
    clock: &mut clock::DetClock,
) -> usize {
    counter.generation = counter.generation.saturating_add(1);
    let generation = counter.generation;
    let entries = cur_trail.entries().get(from_len..).unwrap_or(&[]);
    let mut fixed = 0_usize;
    for entry in entries {
        let slot = entry.column.slot();
        let ranked = pos_of_col.get(slot).is_some_and(|&p| p != usize::MAX);
        let Some(mark) = counter.stamp.get_mut(slot) else {
            continue;
        };
        if !ranked || *mark == generation {
            continue;
        }
        if cur_trail
            .box_of(entry.column)
            .is_some_and(|b| b.fixed_value().is_some())
        {
            *mark = generation;
            fixed = fixed.saturating_add(1);
        }
    }
    clock.record(clock::CounterFamily::Scan, usize_ops(entries.len()));

    fixed
}

/// Returns `true` when finishing the order at its observed cost per fixed integer cannot fit
/// `budget`: `spent * free > budget * fixed`, with `fixed` the deepest fixed count so far.
fn projected_overrun(spent: u64, fixed: usize, free: usize, budget: u64) -> bool {
    u128::from(spent).saturating_mul(usize_u128(free))
        > u128::from(budget).saturating_mul(usize_u128(fixed))
}

fn usize_ops(count: usize) -> u64 {
    u64::try_from(count).unwrap_or(u64::MAX)
}

fn usize_u128(count: usize) -> u128 {
    u128::try_from(count).unwrap_or(u128::MAX)
}

/// Work budget of one fixing order: one priced pass, capped by the remaining job budget.
fn order_budget_cap(order_rem: Option<u64>, pass_cost: u64) -> u64 {
    order_rem.map_or(pass_cost, |rem| rem.min(pass_cost)).max(1)
}

fn evaluate_five_box_corners(
    km: &model::Model,
    st: &structure::Structure,
    obj_coeffs: &[i64],
    boxes: &[trail::ColBox],
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<i64> {
    let ncols = km.num_cols();
    let mut corner_lower = Vec::with_capacity(ncols);
    let mut corner_upper = Vec::with_capacity(ncols);
    let mut corner_mid = Vec::with_capacity(ncols);
    let corner_obj_min = seed_vals_from_boxes(km, st, obj_coeffs, boxes);
    let mut corner_obj_max = Vec::with_capacity(ncols);
    // The objective-guided seed corner touches one entry per column.
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(corner_obj_min.len().max(1)).unwrap_or(u64::MAX),
    );

    let mut col_ops = 0_usize;
    for (c, spec) in km.columns().iter().enumerate() {
        if (c & 63) == 0 && frame.is_expired() {
            return corner_obj_min;
        }
        col_ops = col_ops.saturating_add(1);
        if col_ops >= 64 {
            frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(col_ops.saturating_mul(4)).unwrap_or(u64::MAX),
            );
            col_ops = 0;
        }
        let Some(cbox) = boxes.get(c) else {
            corner_lower.push(0);
            corner_upper.push(0);
            corner_mid.push(0);
            corner_obj_max.push(0);
            continue;
        };
        let zero_clamped = verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0);
        let lo_val = cbox.lower.finite().unwrap_or(zero_clamped);
        let hi_val = cbox.upper.finite().unwrap_or(zero_clamped);
        let mid_val = match (cbox.lower.finite(), cbox.upper.finite()) {
            (Some(lo), Some(hi)) => lo.saturating_add(hi.saturating_sub(lo) / 2),
            _ => zero_clamped,
        };
        let obj_c = obj_coeffs.get(c).copied().unwrap_or(0);
        let locks = st.locks.get(spec.id);
        let obj_max_val = if obj_c > 0 || (obj_c == 0 && locks.down < locks.up) {
            hi_val
        } else if obj_c < 0 || locks.up < locks.down {
            lo_val
        } else {
            zero_clamped
        };
        corner_lower.push(lo_val);
        corner_upper.push(hi_val);
        corner_mid.push(mid_val);
        corner_obj_max.push(obj_max_val);
    }
    if col_ops > 0 {
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(col_ops.saturating_mul(4)).unwrap_or(u64::MAX),
        );
    }

    let mut unique: Vec<Vec<i64>> = Vec::with_capacity(5);
    let mut compared = 0_usize;
    for cand in [
        corner_obj_min,
        corner_lower,
        corner_upper,
        corner_mid,
        corner_obj_max,
    ] {
        compared = compared.saturating_add(unique.len());
        if !unique.contains(&cand) {
            unique.push(cand);
        }
    }
    // Each dedup comparison walks up to `ncols` entries.
    if compared > 0 {
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(compared.saturating_mul(ncols)).unwrap_or(u64::MAX),
        );
    }
    if unique.len() <= 1 || frame.is_expired() {
        return unique.into_iter().next().unwrap_or_default();
    }

    let k = unique.len();
    let cols = km.columns();
    let mut unwidened_viols = vec![0_usize; k];
    let mut widened_viols = vec![0_usize; k];
    let has_cont = verify::has_continuous_columns(km);
    let mut scanned_ops = 0_usize;

    for (r, row) in km.linear_rows().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let terms = km.linear_terms(r);
        scanned_ops = scanned_ops.saturating_add(terms.len().max(1));
        let mut acts = [0_i128; 5];
        let mut ovf = [false; 5];
        let mut int_acts = [0_i128; 5];
        let mut int_ovf = [false; 5];
        let mut cont_min: Option<i128> = Some(0);
        let mut cont_max: Option<i128> = Some(0);

        for term in terms {
            if term.coeff == 0 {
                continue;
            }
            let slot = term.column.slot();
            let Some(spec) = cols.get(slot) else {
                continue;
            };
            let c = i128::from(term.coeff);
            let is_int = !has_cont || spec.integrality == problem::column::Integrality::Integer;
            for idx in 0..k {
                let v = unique
                    .get(idx)
                    .and_then(|vec| vec.get(slot))
                    .copied()
                    .unwrap_or(0);
                if let Some(a_ref) = acts.get_mut(idx)
                    && let Some(o_ref) = ovf.get_mut(idx)
                    && !*o_ref
                {
                    if let Some(prod) = c.checked_mul(i128::from(v))
                        && let Some(next) = a_ref.checked_add(prod)
                    {
                        *a_ref = next;
                    } else {
                        *o_ref = true;
                    }
                }
                if is_int
                    && let Some(ia_ref) = int_acts.get_mut(idx)
                    && let Some(io_ref) = int_ovf.get_mut(idx)
                    && !*io_ref
                {
                    if let Some(prod) = c.checked_mul(i128::from(v))
                        && let Some(next) = ia_ref.checked_add(prod)
                    {
                        *ia_ref = next;
                    } else {
                        *io_ref = true;
                    }
                }
            }
            if !is_int {
                let ep = |b: domain::Endpoint| match b {
                    domain::Endpoint::Finite(v) => c.checked_mul(i128::from(v)),
                    domain::Endpoint::Free => None,
                };
                let (t_lo, t_hi) = if c > 0 {
                    (ep(spec.lower), ep(spec.upper))
                } else {
                    (ep(spec.upper), ep(spec.lower))
                };
                cont_min = match (cont_min, t_lo) {
                    (Some(a), Some(b)) => a.checked_add(b),
                    _ => None,
                };
                cont_max = match (cont_max, t_hi) {
                    (Some(a), Some(b)) => a.checked_add(b),
                    _ => None,
                };
            }
        }

        let (lo, hi) = row.range.bounds();
        let exact_range = (lo.map(i128::from), hi.map(i128::from));
        let widened_lo = match (lo, cont_max) {
            (Some(l), Some(cm)) => Some(i128::from(l).saturating_sub(cm)),
            _ => None,
        };
        let widened_hi = match (hi, cont_min) {
            (Some(h), Some(cm)) => Some(i128::from(h).saturating_sub(cm)),
            _ => None,
        };
        for idx in 0..k {
            let is_ovf = ovf.get(idx).copied().unwrap_or(true);
            let act = acts.get(idx).copied().unwrap_or(0);
            if (is_ovf || row_eval::range_exact_violation_i128(exact_range, act) > 0)
                && let Some(vc) = unwidened_viols.get_mut(idx)
            {
                *vc = vc.saturating_add(1);
            }
            if has_cont {
                let is_iovf = int_ovf.get(idx).copied().unwrap_or(true);
                let iact = int_acts.get(idx).copied().unwrap_or(0);
                if (is_iovf
                    || row_eval::range_exact_violation_i128((widened_lo, widened_hi), iact) > 0)
                    && let Some(vc) = widened_viols.get_mut(idx)
                {
                    *vc = vc.saturating_add(1);
                }
            }
        }
        if scanned_ops >= 256 {
            frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(scanned_ops.max(1)).unwrap_or(u64::MAX),
            );
            scanned_ops = 0;
        }
    }

    for (card_slot, card) in km.cardinalities().iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        let members = km.cardinality_columns(card_slot);
        scanned_ops = scanned_ops.saturating_add(members.len().max(1));
        if scanned_ops >= 256 {
            frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(scanned_ops.max(1)).unwrap_or(u64::MAX),
            );
            scanned_ops = 0;
        }
        let mut ones = [0_i128; 5];
        for cid in members {
            let slot = cid.slot();
            for idx in 0..k {
                let v = unique
                    .get(idx)
                    .and_then(|vec| vec.get(slot))
                    .copied()
                    .unwrap_or(0);
                if let Some(o_ref) = ones.get_mut(idx) {
                    *o_ref = o_ref.saturating_add(i128::from(v));
                }
            }
        }
        let rhs = i128::from(card.rhs);
        for idx in 0..k {
            let sum = ones.get(idx).copied().unwrap_or(0);
            let broken = match card.sense {
                problem::constraint::CardinalitySense::AtMost => sum > rhs,
                problem::constraint::CardinalitySense::AtLeast => sum < rhs,
                problem::constraint::CardinalitySense::Equal => sum != rhs,
            };
            if broken {
                if let Some(vc) = unwidened_viols.get_mut(idx) {
                    *vc = vc.saturating_add(1);
                }
                if has_cont && let Some(vc) = widened_viols.get_mut(idx) {
                    *vc = vc.saturating_add(1);
                }
            }
        }
    }

    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(scanned_ops.max(1)).unwrap_or(u64::MAX),
    );

    let mut best_idx = 0_usize;
    let mut best_key: Option<(usize, usize, i128, usize)> = None;
    for (idx, vals) in unique.iter().enumerate() {
        let uv = unwidened_viols.get(idx).copied().unwrap_or(usize::MAX);
        let wv = if has_cont {
            widened_viols.get(idx).copied().unwrap_or(usize::MAX)
        } else {
            uv
        };
        let obj: i128 = obj_coeffs
            .iter()
            .zip(vals.iter())
            .fold(0_i128, |acc, (&c, &v)| {
                acc.saturating_add(i128::from(c).saturating_mul(i128::from(v)))
            });
        let key = (uv.min(wv), uv, obj, idx);
        if best_key.is_none_or(|bk| key < bk) {
            best_key = Some(key);
            best_idx = idx;
        }
    }

    unique.swap_remove(best_idx)
}

fn seed_vals_from_boxes(
    km: &model::Model,
    st: &structure::Structure,
    obj_coeffs: &[i64],
    boxes: &[trail::ColBox],
) -> Vec<i64> {
    let mut vals = vec![0_i64; km.num_cols()];
    for (c, spec) in km.columns().iter().enumerate() {
        let Some(cbox) = boxes.get(c) else {
            continue;
        };
        let obj_c = obj_coeffs.get(c).copied().unwrap_or(0);
        if let Some(target) = vals.get_mut(c) {
            *target = verify::initial_integer_seed_in_box(cbox, obj_c, st.locks.get(spec.id));
        }
    }

    vals
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};
    use milp_model::kernel::{model, trail};
    use milp_model::policy;

    use crate::heur::verify;

    #[test]
    fn lock_fixing_finds_feasible_multi_constraint_assignment() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");

        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_linear(
            [(x1, 1_i64), (x2, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("c1");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 5_i64), (x1, 3_i64), (x2, 2_i64), (x3, 4_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let out = super::run_lock_fixing(
            &km,
            None,
            &policy::LpBridgePolicy::default(),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(matches!(out, super::LockFixingOutcome::Candidate(_)));
    }

    fn pigeonhole_model(pigeons: usize, holes: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let x: Vec<Vec<_>> = (0..pigeons)
            .map(|_| (0..holes).map(|_| b.add_binary().expect("x")).collect())
            .collect();
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        for row in &x {
            b.add_linear(
                row.iter().map(|&c| (c, 1_i64)),
                problem::scalar::LinearRange::eq(1_i64),
                origin,
            )
            .expect("assign");
        }
        for h in 0..holes {
            b.add_linear(
                x.iter().filter_map(|row| row.get(h).map(|&c| (c, 1_i64))),
                problem::scalar::LinearRange::le(1_i64),
                origin,
            )
            .expect("capacity");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            x.iter().flatten().map(|&c| (c, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        model::Model::from_problem(&b.build().expect("prob")).expect("km")
    }

    /// Spend of one lock-fixing run on `km` under an explicit job frame budget.
    fn lock_fixing_spend(
        km: &model::Model,
        frame_budget_sub_ticks: u64,
    ) -> (u64, super::LockFixingSuiteResult) {
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame_sub_ticks(frame_budget_sub_ticks);
        let res = super::run_lock_fixing_in_suite(
            km,
            None,
            &policy::LpBridgePolicy::default(),
            super::LockFixingSuiteOpts {
                shared_model: None,
                local_boxes: None,
                frame_budget_sub_ticks: Some(frame_budget_sub_ticks),
                defer_completion: false,
                active_slot: 0,
            },
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        (clk.spent_sub_ticks(), res)
    }

    #[test]
    fn backtracked_orders_stop_once_their_fix_rate_cannot_finish() {
        // Ladder over free counts: the stop point scales with `free / fixed`, never a cliff.
        for free in [1_usize, 16, 1_024, 1 << 20] {
            let free_u64 = u64::try_from(free).expect("free");
            let budget = free_u64 << 10;
            for fixed in [1_usize, free / 4, free / 2, free] {
                let fixed = fixed.max(1);
                let at_rate = u64::try_from(fixed).expect("fixed") << 10;
                assert!(!super::projected_overrun(at_rate, fixed, free, budget));
                assert!(super::projected_overrun(at_rate + 1, fixed, free, budget));
            }
            assert!(!super::projected_overrun(0, 0, free, budget));
            assert!(super::projected_overrun(1, 0, free, budget));
        }
        assert!(!super::projected_overrun(
            u64::MAX,
            usize::MAX,
            usize::MAX,
            u64::MAX
        ));
    }

    #[test]
    fn fix_counter_counts_each_newly_fixed_ranked_column_once() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        let w = b.add_integer(0, 10).expect("w");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x, 1_i64), (y, 1), (w, 1)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut tr = trail::Trail::from_model(&km);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        // `y` is not ranked, so fixing it is not progress.
        let pos_of_col = vec![0, usize::MAX, 1];
        let mut counter = super::FixCounter {
            stamp: vec![0; 3],
            generation: 0,
        };

        let start = tr.len();
        let _ = tr.push_decision(trail::Literal::lower(x, 1)).expect("x");
        let _ = tr.propagate(trail::Literal::upper(y, 0), trail::TrailReason::Decision);
        let _ = tr.propagate(trail::Literal::lower(w, 3), trail::TrailReason::Decision);
        assert_eq!(
            super::count_new_fixes(&tr, start, &pos_of_col, &mut counter, &mut clk),
            1
        );

        // Two entries fix `w`; it counts once.
        let start = tr.len();
        let _ = tr.propagate(trail::Literal::lower(w, 5), trail::TrailReason::Decision);
        let _ = tr.propagate(trail::Literal::upper(w, 5), trail::TrailReason::Decision);
        assert_eq!(
            super::count_new_fixes(&tr, start, &pos_of_col, &mut counter, &mut clk),
            1
        );
        assert!(clk.spent_sub_ticks() > 0);
    }

    #[test]
    fn orders_share_the_job_budget_without_an_up_front_split() {
        // Infeasible models try every order; a larger job budget never buys less work.
        for (pigeons, holes) in [(3_usize, 2_usize), (5, 4), (8, 7)] {
            let km = pigeonhole_model(pigeons, holes);
            let clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let pass = verify::initial_propagation_cap_sub_ticks(&clk, &km);
            let mut prev = 0_u64;
            for passes in [1_u64, 2, 4, 8] {
                let budget = pass.saturating_mul(passes);
                let (spent, res) = lock_fixing_spend(&km, budget);
                assert!(
                    res.candidate.is_none(),
                    "pigeonhole instances are infeasible"
                );
                assert!(spent >= prev, "{pigeons}x{holes}: {spent} < {prev}");
                prev = spent;
            }
        }
        assert_eq!(super::order_budget_cap(Some(10_000), 4_000), 4_000);
        assert_eq!(super::order_budget_cap(Some(3_000), 4_000), 3_000);
        assert_eq!(super::order_budget_cap(None, 4_000), 4_000);
        assert_eq!(super::order_budget_cap(Some(0), 4_000), 1);
    }

    /// `groups` exactly-one rows of `width` binaries plus one capacity row over all columns.
    fn assignment_model(groups: usize, width: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let x: Vec<Vec<_>> = (0..groups)
            .map(|_| (0..width).map(|_| b.add_binary().expect("x")).collect())
            .collect();
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        for row in &x {
            b.add_linear(
                row.iter().map(|&c| (c, 1_i64)),
                problem::scalar::LinearRange::eq(1_i64),
                origin,
            )
            .expect("assign");
        }
        b.add_linear(
            x.iter()
                .flatten()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from(i % width).unwrap_or(0) + 1)),
            problem::scalar::LinearRange::le(i64::try_from(groups.saturating_mul(width)).unwrap()),
            origin,
        )
        .expect("capacity");
        b.add_level(
            problem::objective::Sense::Minimize,
            x.iter()
                .flatten()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from((i * 7) % 11).unwrap_or(0))),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        model::Model::from_problem(&b.build().expect("prob")).expect("km")
    }

    #[test]
    fn one_order_completes_a_full_pass_within_the_stage_job_budget_across_sizes() {
        // Under the pre-LP job budget, the first order completes a full pass at every size.
        let gate = policy::BeforeLpGatePolicy::default();
        for (groups, width) in [(8_usize, 4_usize), (64, 16), (512, 32), (2_048, 64)] {
            let km = assignment_model(groups, width);
            let nnz = u64::try_from(km.total_nnz()).unwrap();
            let ints = u64::try_from(km.num_integer_cols()).unwrap();
            let job_budget = gate.fix_propagate.sub_ticks(nnz, ints) / 2;
            let clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let pass = verify::initial_propagation_cap_sub_ticks(&clk, &km);
            assert!(
                job_budget > pass,
                "{groups}x{width}: the job must afford one priced pass"
            );
            let (spent, res) = lock_fixing_spend(&km, job_budget);
            let cand = res.candidate.expect("one full fixing pass yields a point");
            assert_eq!(cand.values.len(), km.num_cols());
            assert!(
                spent <= job_budget,
                "{groups}x{width}: {spent} > {job_budget}"
            );
        }
    }

    #[test]
    fn lock_fixing_chronological_backtrack_survives_column_permutations() {
        // Test across multiple column permutations of a coupled binary chain where
        // greedy lock/cost preference on `a` fails downstream (`b = 1` vs `b = 0`)
        // and requires unwinding PropFrame back to `a` and flipping to `a = 1`.
        let permutations: [[usize; 5]; 3] = [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [2, 0, 4, 1, 3]];
        for perm in permutations {
            let mut b = problem::builder::Builder::new();
            let raw_cols: Vec<_> = (0..5).map(|_| b.add_binary().expect("bin")).collect();
            let a = raw_cols
                .get(perm.first().copied().unwrap_or(0))
                .copied()
                .expect("a");
            let b_col = raw_cols
                .get(perm.get(1).copied().unwrap_or(0))
                .copied()
                .expect("b");
            let c = raw_cols
                .get(perm.get(2).copied().unwrap_or(0))
                .copied()
                .expect("c");
            let d = raw_cols
                .get(perm.get(3).copied().unwrap_or(0))
                .copied()
                .expect("d");
            let e = raw_cols
                .get(perm.get(4).copied().unwrap_or(0))
                .copied()
                .expect("e");

            b.add_linear(
                [(a, 1_i64), (b_col, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("c0");
            b.add_linear(
                [(b_col, 1_i64), (a, -1_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
            )
            .expect("c1");
            b.add_linear(
                [(a, 1_i64), (c, 1_i64), (e, 1_i64)],
                problem::scalar::LinearRange::ge(3_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
            )
            .expect("c2");
            b.add_cardinality(
                [b_col, d],
                problem::constraint::CardinalitySense::Equal,
                1,
                problem::constraint::Origin::Model(problem::constraint::Tag::new(3)),
            )
            .expect("card");
            b.add_level(
                problem::objective::Sense::Minimize,
                [
                    (a, 5_i64),
                    (b_col, 4_i64),
                    (c, 3_i64),
                    (d, 2_i64),
                    (e, 1_i64),
                ],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");

            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
            let out = super::run_lock_fixing(
                &km,
                None,
                &policy::LpBridgePolicy::default(),
                None,
                frame.clock_mut(),
            )
            .expect("ok");
            let _ = frame.finish();
            assert!(
                matches!(out, super::LockFixingOutcome::Candidate(_)),
                "expected feasible candidate under perm {perm:?}, got {out:?}"
            );
        }
    }

    fn build_zero_obj_coupled_cover_model(
        items: usize,
        groups: usize,
        k_cap: usize,
        perm_mode: usize,
    ) -> model::Model {
        let mut group_covers: Vec<Vec<usize>> = Vec::with_capacity(groups);
        for g in 0..groups {
            let mut covered = Vec::new();
            for p in 0..items {
                let miss_a = (g.saturating_mul(3).saturating_add(1)) % items;
                let miss_b = (g.saturating_mul(5).saturating_add(7)) % items;
                let skip = if g < k_cap {
                    p % k_cap != g && (p == miss_a || p == miss_b)
                } else {
                    p == miss_a || p == miss_b
                };
                if !skip {
                    covered.push(p);
                }
            }
            group_covers.push(covered);
        }

        let mut x_specs = Vec::new();
        for (g, cov) in group_covers.iter().enumerate() {
            for &p in cov {
                x_specs.push((g, p));
            }
        }
        let n_base = groups + 1;
        let total = n_base + x_specs.len();
        let mut order: Vec<usize> = (0..total).collect();
        match perm_mode {
            1 => order.reverse(),
            2 => order.sort_by_key(|&i| (i.wrapping_mul(2_654_435_761)) % 1_000_003),
            _ => {}
        }

        let mut b = problem::builder::Builder::new();
        let mut logical_to_col = vec![problem::column::Id::new(0); total];
        for &log_idx in &order {
            let cid = if log_idx == groups {
                b.add_integer(0, i64::try_from(items.saturating_mul(24)).unwrap_or(100))
                    .expect("tmax")
            } else {
                b.add_binary().expect("bin")
            };
            if let Some(slot) = logical_to_col.get_mut(log_idx) {
                *slot = cid;
            }
        }

        let u_cols: Vec<_> = (0..groups)
            .filter_map(|g| logical_to_col.get(g).copied())
            .collect();
        let t_max = logical_to_col.get(groups).copied().expect("tmax");
        let tag = problem::constraint::Tag::new(0);

        b.add_linear(
            u_cols.iter().map(|&u| (u, 1_i64)),
            problem::scalar::LinearRange::le(i64::try_from(k_cap).unwrap_or(2)),
            problem::constraint::Origin::Model(tag),
        )
        .expect("u_cap");

        let mut item_rows: Vec<Vec<(problem::column::Id, i64)>> = vec![Vec::new(); items];
        let mut epi_rows: Vec<Vec<(problem::column::Id, i64)>> =
            vec![vec![(t_max, -1_i64)]; groups];

        for (x_idx, &(g, p)) in x_specs.iter().enumerate() {
            let x_col = logical_to_col.get(n_base + x_idx).copied().expect("x");
            let u_g = u_cols.get(g).copied().expect("u_g");
            b.add_linear(
                [(x_col, 1_i64), (u_g, -1_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("vub");
            if let Some(ir) = item_rows.get_mut(p) {
                ir.push((x_col, 1_i64));
            }
            if let Some(er) = epi_rows.get_mut(g) {
                let dur = i64::try_from(((g + p) % 17) + 4).unwrap_or(5);
                er.push((x_col, dur));
            }
        }

        if perm_mode == 1 {
            item_rows.reverse();
            epi_rows.reverse();
        }
        for er in epi_rows {
            b.add_linear(
                er,
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("epi");
        }
        for ir in item_rows {
            b.add_linear(
                ir,
                problem::scalar::LinearRange::eq(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("item");
        }

        b.add_level(
            problem::objective::Sense::Minimize,
            Vec::<(problem::column::Id, i64)>::new(),
            1_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l0");

        let prob = b.build().expect("prob");
        model::Model::from_problem(&prob).expect("km")
    }

    #[test]
    fn lock_fixing_solves_zero_obj_coupled_vub_card_across_permutations() {
        for &(items, groups, k_cap) in &[(30_usize, 15_usize, 2_usize), (60, 25, 2), (100, 30, 3)] {
            for perm_mode in [0_usize, 1, 2] {
                let km = build_zero_obj_coupled_cover_model(items, groups, k_cap, perm_mode);
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
                let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
                let out = super::run_lock_fixing(
                    &km,
                    None,
                    &policy::LpBridgePolicy::default(),
                    None,
                    frame.clock_mut(),
                )
                .expect("ok");
                let _ = frame.finish();
                assert!(
                    matches!(out, super::LockFixingOutcome::Candidate(_)),
                    "lock_fixing failed for ({items}x{groups}, K={k_cap}, perm={perm_mode}): got {out:?}"
                );
            }
        }
    }

    #[test]
    fn lock_fixing_reserves_completion_budget_on_mixed_integer_model() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 2_i64), (x1, 1_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let budget = clock::DetClock::work_units_to_sub_ticks(24_576);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let out = super::run_lock_fixing_in_frame(
            &km,
            None,
            &policy::LpBridgePolicy::default(),
            Some(budget),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(
            matches!(out, super::LockFixingOutcome::Candidate(_)),
            "lock_fixing with frame budget reserve must complete continuous columns: got {out:?}"
        );
    }

    #[test]
    fn order_configs_cover_five_distinct_orders_without_backtrack_cliff() {
        let orders: Vec<(super::FixingOrder, super::PrefRule)> = super::ORDER_CONFIGS
            .iter()
            .map(|c| (c.order, c.pref))
            .collect();
        assert_eq!(orders.len(), 5);
        assert_eq!(
            orders.first().map(|o| o.0),
            Some(super::FixingOrder::LockScore)
        );
        assert_eq!(
            orders.get(4).map(|o| o.0),
            Some(super::FixingOrder::TightRowDegree)
        );
    }

    #[test]
    fn five_corner_unwidened_sweep_repairs_a_bounded_integer_model() {
        // Two-variable bounded integer model where midpoint (5, 5) is immediately feasible
        // (lower=(0,0), upper=(10,10) both violate x0 + x1 == 10 or x0 - x1 == 0? No:
        // x0 + x1 == 10, x0 <= 6, x1 <= 6, min 0: obj-min=(0,0), lower=(0,0), upper=(6,6),
        // midpoint=(3,3) -> exact sweep repairs (3,3) to feasible (4,6)/(5,5)!).
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 6).expect("x0");
        let x1 = b.add_integer(0, 6).expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::eq(10_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("eq10");
        b.add_linear(
            [(x0, 1_i64), (x1, -1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("diff_le");
        b.add_linear(
            [(x1, 1_i64), (x0, -1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("diff_ge");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let out = super::run_lock_fixing(
            &km,
            None,
            &policy::LpBridgePolicy::default(),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(matches!(out, super::LockFixingOutcome::Candidate(_)));
    }

    #[test]
    fn order_configs_backtrack_and_repair_coupled_binary_constraints() {
        // Coupled binary system with opposing lock biases where sequential passes and
        // chronological backtracking across `ORDER_CONFIGS` discover a valid solution.
        let mut b = problem::builder::Builder::new();
        let x: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
        let c = |idx: usize| x.get(idx).copied().expect("col");
        // x0 + x1 == 1, x1 + x2 == 1, x2 + x3 == 1, x3 + x4 == 1, x4 + x5 == 1, x5 + x0 <= 1
        for i in 0..5 {
            b.add_linear(
                [(c(i), 1_i64), (c(i + 1), 1_i64)],
                problem::scalar::LinearRange::eq(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(i).unwrap_or(0),
                )),
            )
            .expect("eq1");
        }
        b.add_linear(
            [(c(0), 1_i64), (c(5), 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(5)),
        )
        .expect("le1");
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(c(0), 10_i64), (c(2), 1_i64), (c(4), 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let out = super::run_lock_fixing(
            &km,
            None,
            &policy::LpBridgePolicy::default(),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(matches!(out, super::LockFixingOutcome::Candidate(_)));
    }

    #[test]
    fn chronological_backtrack_budget_stops_thrashing_without_holes_across_ladder() {
        // Parametric continuity: across cluster scales, an infeasible/high-cost prefix decision
        // forces real chronological backtracking and `in_backtrack_revisit` re-propagation until
        // the `DetClock` backtrack budget stops unwinding without leaving trail holes or stalling
        // downstream feasible pairs.
        for &clusters in &[2_usize, 6, 12] {
            let mut b = problem::builder::Builder::new();
            // Coupled anti-1-opt 4-variable block (`total_locks = 3` per col) so all 5 single-var
            // corners stop in `interval_sweep` local minima and active orders must execute.
            let p = b.add_binary().expect("p");
            let q = b.add_binary().expect("q");
            let r = b.add_binary().expect("r");
            let w = b.add_binary().expect("w");
            // Intermediate feasible chain (`m = 20 * clusters`, `total_locks = 6` down via
            // compact 3-variable clauses reusing `t` itself, so `t` exceeds half of all columns
            // before `pigeonhole(4, 3)` (`3` locks) and builds a deep `stack` before conflict).
            let chain_len = clusters * 20;
            let t: Vec<_> = (0..chain_len)
                .map(|_| b.add_binary().expect("chain_t"))
                .collect();
            // Coupled conflict core: 4-pigeon / 3-hole block (`total_locks = 3` per col), ranked
            // after `t`, forcing repeated conflicts and unwinds into the chain.
            let mut ph = Vec::with_capacity(12);
            for _ in 0..12 {
                ph.push(b.add_binary().expect("ph"));
            }
            let suffix_pairs = clusters * 4;
            let u: Vec<_> = (0..suffix_pairs)
                .map(|_| b.add_binary().expect("suf_u"))
                .collect();
            let v: Vec<_> = (0..suffix_pairs)
                .map(|_| b.add_binary().expect("suf_v"))
                .collect();

            let mut tag = 0_u32;
            let mut next_tag = || {
                let out = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag));
                tag = tag.saturating_add(1);
                out
            };

            b.add_linear(
                [(p, 1_i64), (q, 1_i64), (r, 1_i64), (w, 1_i64)],
                problem::scalar::LinearRange::eq(2_i64),
                next_tag(),
            )
            .expect("pqrw_sum");
            b.add_linear(
                [(p, 1_i64), (q, -1_i64), (r, 1_i64), (w, -1_i64)],
                problem::scalar::LinearRange::eq(0_i64),
                next_tag(),
            )
            .expect("pqrw_alt1");
            b.add_linear(
                [(p, 1_i64), (q, 1_i64), (r, -1_i64), (w, -1_i64)],
                problem::scalar::LinearRange::eq(0_i64),
                next_tag(),
            )
            .expect("pqrw_alt2");

            for idx in 0..chain_len {
                if let (Some(&t0), Some(&t1), Some(&t2)) = (
                    t.get(idx),
                    t.get((idx + 1) % chain_len),
                    t.get((idx + 2) % chain_len),
                ) {
                    b.add_linear(
                        [(t0, 1_i64), (t1, 1_i64), (t2, 1_i64)],
                        problem::scalar::LinearRange::ge(1_i64),
                        next_tag(),
                    )
                    .expect("t_link3");
                }
                if let (Some(&ta), Some(&tb)) = (t.get(idx), t.get((idx + 3) % chain_len))
                    && let Some(&tc) = t.get((idx + 6) % chain_len)
                {
                    b.add_linear(
                        [(ta, 1_i64), (tb, 1_i64), (tc, 1_i64)],
                        problem::scalar::LinearRange::ge(1_i64),
                        next_tag(),
                    )
                    .expect("t_link6");
                }
            }

            // Pigeonhole(4, 3): 4 rows sum==1 across 3 holes, 3 rows sum<=1 across 4 pigeons.
            for pigeon in 0..4_usize {
                let mut terms = Vec::with_capacity(3);
                for hole in 0..3_usize {
                    if let Some(&col) = ph.get(pigeon * 3 + hole) {
                        terms.push((col, 1_i64));
                    }
                }
                b.add_linear(terms, problem::scalar::LinearRange::eq(1_i64), next_tag())
                    .expect("ph_eq");
            }
            for hole in 0..3_usize {
                let mut terms = Vec::with_capacity(4);
                for pigeon in 0..4_usize {
                    if let Some(&col) = ph.get(pigeon * 3 + hole) {
                        terms.push((col, 1_i64));
                    }
                }
                b.add_linear(terms, problem::scalar::LinearRange::le(1_i64), next_tag())
                    .expect("ph_le");
            }

            for (&u_i, &v_i) in u.iter().zip(v.iter()) {
                b.add_linear(
                    [(u_i, 1_i64), (v_i, 1_i64)],
                    problem::scalar::LinearRange::eq(1_i64),
                    next_tag(),
                )
                .expect("suf_eq");
            }

            let mut obj = vec![(p, 1_i64), (q, 1_i64), (r, 1_i64), (w, 1_i64)];
            for &col in &ph {
                obj.push((col, 1_i64));
            }
            for &u_i in &u {
                obj.push((u_i, 1_i64));
            }
            for &v_i in &v {
                obj.push((v_i, 2_i64));
            }
            b.add_level(
                problem::objective::Sense::Minimize,
                obj,
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");

            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let pass_cap = clock::DetClock::work_units_to_sub_ticks(
                u64::try_from(km.total_nnz()).unwrap_or(1).saturating_mul(6),
            );
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(pass_cap));
            let mut obs = TestObserver::default();
            let res = super::run_lock_fixing_observed(
                &km,
                None,
                &policy::LpBridgePolicy::default(),
                super::LockFixingSuiteOpts {
                    shared_model: None,
                    local_boxes: None,
                    frame_budget_sub_ticks: Some(pass_cap),
                    defer_completion: false,
                    active_slot: 0,
                },
                None,
                frame.clock_mut(),
                &mut obs,
            )
            .expect("ok");
            let _ = frame.finish();
            assert!(
                obs.orders_run >= 1,
                "clusters={clusters}: active_orders must execute"
            );
            assert!(
                obs.backtracks >= 1,
                "clusters={clusters}: gadget must trigger chronological backtracking"
            );
            assert!(
                obs.backtrack_revisit_steps >= 1,
                "clusters={clusters}: unwind must enter in_backtrack_revisit"
            );
            assert!(
                obs.backtrack_budget_hits >= 1,
                "clusters={clusters}: backtrack budget must engage and bound thrashing"
            );
            assert_eq!(
                obs.holes_in_eval_prefix, 0,
                "clusters={clusters}: backtrack stopping must leave zero skipped holes in eval prefix"
            );
            assert!(res.candidate.is_some() || res.partial.is_some());
        }
    }

    #[test]
    fn small_model_unwind_does_not_saturate_on_one_wu_floor() {
        // Small model whose `pass_cost` produces a per-order backtrack budget under 1 WU
        // (`1_024` sub-ticks): Order 0 (`LockScore`) fixes `s = 1` (`total_locks = 3`,
        // `up=1 < down=2`), then `t = 1` (`total_locks = 3`), then hits a double conflict at
        // `(y0, y1, y2)` (`total_locks = 4`). It must unwind `t` (revisiting `y` under
        // `in_backtrack_revisit`) and then unwind `s` to `s = 0` to find `Candidate`; a
        // synthetic 1-WU per-unwind floor would saturate the `< 1 WU` budget on `t` alone.
        let mut b = problem::builder::Builder::new();
        let p = b.add_binary().expect("p");
        let q = b.add_binary().expect("q");
        let r = b.add_binary().expect("r");
        let w = b.add_binary().expect("w");
        let s = b.add_binary().expect("s");
        let t = b.add_binary().expect("t");
        let y0 = b.add_binary().expect("y0");
        let y1 = b.add_binary().expect("y1");
        let y2 = b.add_binary().expect("y2");

        let mut tag = 0_u32;
        let mut mk = || {
            let out = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag));
            tag = tag.saturating_add(1);
            out
        };
        // Anti-1-opt 4-var block (`total_locks = 3`) so corners stall before active orders run.
        b.add_linear(
            [(p, 1_i64), (q, 1_i64), (r, 1_i64), (w, 1_i64)],
            problem::scalar::LinearRange::eq(2_i64),
            mk(),
        )
        .expect("pqrw0");
        b.add_linear(
            [(p, 1_i64), (q, -1_i64), (r, 1_i64), (w, -1_i64)],
            problem::scalar::LinearRange::eq(0_i64),
            mk(),
        )
        .expect("pqrw1");
        b.add_linear(
            [(p, 1_i64), (q, 1_i64), (r, -1_i64), (w, -1_i64)],
            problem::scalar::LinearRange::eq(0_i64),
            mk(),
        )
        .expect("pqrw2");

        // `LockScore` ranks largest `total_locks * 4 + |down - up|` FIRST:
        // `(p,q,r,w)` = 24, `s` = 23 (`4` down + `1` up => `s=1`), `t` = 20 (`4` down + `0` up =>
        // `t=1`), `(y0,y1,y2)` = 13 (`1` down + `2` up). Keep `(a*,b*,d*)` at `1` lock each (`<= 7`)
        // by distributing distinct slack variables across each clause so `s` precedes `t` precedes `y*`.
        let mut s_slack = Vec::with_capacity(8);
        for _ in 0..8 {
            s_slack.push(b.add_binary().expect("s_slack"));
        }
        for pair in s_slack.chunks_exact(2) {
            if let [x0, x1] = *pair {
                b.add_linear(
                    [(s, 1_i64), (x0, 1_i64), (x1, 1_i64)],
                    problem::scalar::LinearRange::ge(1_i64),
                    mk(),
                )
                .expect("s_down");
            }
        }
        let mut t_slack = Vec::with_capacity(8);
        for _ in 0..8 {
            t_slack.push(b.add_binary().expect("t_slack"));
        }
        for pair in t_slack.chunks_exact(2) {
            if let [x0, x1] = *pair {
                b.add_linear(
                    [(t, 1_i64), (x0, 1_i64), (x1, 1_i64)],
                    problem::scalar::LinearRange::ge(1_i64),
                    mk(),
                )
                .expect("t_down");
            }
        }

        // `(y0, y1, y2)`: feasible only when `s = 0` (`y0=1, y1=1, y2=0`), infeasible when `s = 1`.
        // Each `y_i` has 1 down + 2 up => `total_locks = 3`, `primary = 13 < 20 (t) < 23 (s)`.
        b.add_linear(
            [(y0, 1_i64), (y1, 1_i64), (y2, 1_i64)],
            problem::scalar::LinearRange::ge(2_i64),
            mk(),
        )
        .expect("ge2");
        b.add_linear(
            [(y0, 1_i64), (y1, 1_i64), (s, 1_i64)],
            problem::scalar::LinearRange::le(2_i64),
            mk(),
        )
        .expect("le_s");
        b.add_linear(
            [(y1, 1_i64), (y2, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            mk(),
        )
        .expect("le1b");
        b.add_linear(
            [(y0, 1_i64), (y2, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            mk(),
        )
        .expect("le1c");

        b.add_level(
            problem::objective::Sense::Minimize,
            vec![(p, 1_i64), (q, 1_i64), (r, 1_i64), (w, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        // `unit_sub_ticks()` makes `pass_cost` < 16 WU (< 16_384 sub-ticks), so
        // `backtrack_budget_sub_ticks < 1_024` (1 WU). Unwinding `t` then `s` to `s = 0`
        // proves actual sub-tick accounting instead of saturating on a 1-WU unwind floor.
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk = clock::DetClock::new(
            clock::WorkerId::new(0),
            clock::FamilyWeights::unit_sub_ticks(),
        );
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));
        let mut obs = TestObserver::default();
        let res = super::run_lock_fixing_observed(
            &km,
            None,
            &policy::LpBridgePolicy::default(),
            super::LockFixingSuiteOpts {
                shared_model: None,
                local_boxes: None,
                frame_budget_sub_ticks: None,
                defer_completion: false,
                active_slot: 0,
            },
            None,
            frame.clock_mut(),
            &mut obs,
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(
            obs.min_backtrack_budget_sub_ticks < clock::DetClock::work_units_to_sub_ticks(1),
            "expected < 1 WU backtrack budget on small model, got {}",
            obs.min_backtrack_budget_sub_ticks
        );
        assert!(obs.orders_run >= 1);
        assert!(
            obs.backtracks >= 2,
            "expected >= 2 unwinds (past t to s=0), got {}",
            obs.backtracks
        );
        assert_eq!(obs.holes_in_eval_prefix, 0);
        assert!(res.candidate.is_some());
    }

    struct TestObserver {
        orders_run: usize,
        backtracks: usize,
        backtrack_revisit_steps: usize,
        backtrack_revisit_flip_steps: usize,
        backtrack_budget_hits: usize,
        max_backtrack_spent_sub_ticks: u64,
        min_backtrack_budget_sub_ticks: u64,
        holes_in_eval_prefix: usize,
        attempted: Vec<bool>,
        deepest_attempted: Vec<bool>,
    }

    impl Default for TestObserver {
        fn default() -> Self {
            Self {
                orders_run: 0,
                backtracks: 0,
                backtrack_revisit_steps: 0,
                backtrack_revisit_flip_steps: 0,
                backtrack_budget_hits: 0,
                max_backtrack_spent_sub_ticks: 0,
                min_backtrack_budget_sub_ticks: u64::MAX,
                holes_in_eval_prefix: 0,
                attempted: Vec::new(),
                deepest_attempted: Vec::new(),
            }
        }
    }

    impl super::LockFixingObserver for TestObserver {
        fn on_order_start(&mut self, ranked_len: usize, backtrack_budget_sub_ticks: u64) {
            self.orders_run = self.orders_run.saturating_add(1);
            self.min_backtrack_budget_sub_ticks = self
                .min_backtrack_budget_sub_ticks
                .min(backtrack_budget_sub_ticks);
            self.attempted = vec![false; ranked_len];
            self.deepest_attempted = vec![false; ranked_len];
        }

        fn on_swap(&mut self, a: usize, b: usize) {
            self.attempted.swap(a, b);
        }

        fn on_attempted(&mut self, pos: usize) {
            if let Some(slot) = self.attempted.get_mut(pos) {
                *slot = true;
            }
        }

        fn on_revisit_step(&mut self) {
            self.backtrack_revisit_steps = self.backtrack_revisit_steps.saturating_add(1);
        }

        fn on_revisit_flip_step(&mut self) {
            self.backtrack_revisit_flip_steps = self.backtrack_revisit_flip_steps.saturating_add(1);
        }

        fn on_backtrack_budget_hit(&mut self) {
            self.backtrack_budget_hits = self.backtrack_budget_hits.saturating_add(1);
        }

        fn on_snapshot_deepest(&mut self) {
            self.deepest_attempted = self.attempted.clone();
        }

        fn on_unwind_from(&mut self, pos: usize) {
            if let Some(tail) = self.attempted.get_mut(pos..) {
                tail.fill(false);
            }
        }

        fn on_order_finish(
            &mut self,
            backtracks: usize,
            backtrack_spent_sub_ticks: u64,
            use_deepest: bool,
            deepest_pos: usize,
            pos: usize,
        ) {
            self.backtracks = self.backtracks.saturating_add(backtracks);
            self.max_backtrack_spent_sub_ticks = self
                .max_backtrack_spent_sub_ticks
                .max(backtrack_spent_sub_ticks);
            let (check_slice, limit) = if use_deepest {
                (
                    self.deepest_attempted.as_slice(),
                    deepest_pos.min(self.deepest_attempted.len()),
                )
            } else {
                (self.attempted.as_slice(), pos.min(self.attempted.len()))
            };
            let holes = check_slice
                .get(..limit)
                .map_or(0, |s| s.iter().filter(|&&seen| !seen).count());
            self.holes_in_eval_prefix = self.holes_in_eval_prefix.saturating_add(holes);
        }
    }
}
