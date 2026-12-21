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

use crate::adapter_budget::split_mixed_integer_frame_budget;
use crate::{self as heur, interval_sweep, row_eval, verify};

mod corners;
mod guard_cover;
mod ranking;

#[cfg(test)]
mod tests;

use self::corners::{evaluate_five_box_corners, seed_vals_from_boxes};
use self::guard_cover::GuardCoverTracker;
use self::ranking::{
    FixCounter, PropStepCtx, choose_decision, complement_literal, compute_order_metrics,
    count_new_fixes, order_budget_cap, projected_overrun, rank_free_integers,
    try_emit_partial_or_repaired, try_push_and_propagate, usize_ops,
};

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
