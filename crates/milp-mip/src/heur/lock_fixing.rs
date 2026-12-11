//! Multi-order lock-, degree-, tight-row-, and objective-guided constraint
//! propagation fixing with chronological backtracking.
//!
//! Seeds and repairs initial domains via [`interval_sweep::sweep_in_place`],
//! then sequentially fixes integer columns along lock, degree, objective, and
//! tight-row priority orders using incremental [`propagation::Propagation`]
//! and bounded [`PropFrame`] chronological backtracking before final sweep and
//! exact continuous completion.

use std::sync::Arc;

use milp_core::{clock, domain, problem};

use crate::heur::{interval_sweep, row_eval, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::{heur, policy};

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
    /// Heuristic aborted on budget, conflict, or cancellation with no seed.
    Unsolved,
}

#[derive(Clone, Copy, Debug)]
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
    col: problem::column::Id,
    side: domain::Side,
    val: i64,
    trail_mark: trail::TrailMark,
    prop_mark: usize,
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
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(LockFixingOutcome::Unsolved);
    }

    let slot = heur::ledger::RuleFamily::LockFixing.slot();
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(LockFixingOutcome::Unsolved);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(LockFixingOutcome::Unsolved);
    }

    let metrics = compute_order_metrics(km, clock);
    let km_arc = Arc::new(km.clone());
    let mut base_prop = propagation::Propagation::new(Arc::clone(&km_arc));
    let mut base_trail = trail::Trail::from_model(km);
    let level_id = km
        .levels()
        .first()
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let init_prop_cap = u64::try_from(ncols.clamp(512, 4_096))
        .unwrap_or(512)
        .saturating_mul(2_048);
    let initial_prop_ok = {
        let mut pframe = clock.push_frame_sub_ticks(init_prop_cap.max(1));
        let out = base_prop.propagate(&mut base_trail, st, level_id, None, pframe.clock_mut());
        let _ = pframe.finish();
        match out {
            propagation::PropagateOutcome::Consistent { .. } => true,
            propagation::PropagateOutcome::BudgetExpired { .. } => {
                base_trail = trail::Trail::from_model(km);
                base_prop = propagation::Propagation::new(Arc::clone(&km_arc));
                false
            }
            propagation::PropagateOutcome::Conflict { .. } => {
                return Ok(LockFixingOutcome::Unsolved);
            }
        }
    };

    let mut best_partial: Option<(usize, Vec<i64>)> = None;

    // Try a fast initial box-seed + 1-opt interval sweep before diving.
    if !clock.is_frame_expired() && !clock::CancelToken::any_cancelled(cancel) {
        let mut init_vals = seed_vals_from_boxes(km, st, &metrics.obj_coeffs, base_trail.boxes());
        let nnz = u64::try_from(km.total_nnz().max(1)).unwrap_or(1);
        let sweep_cap = nnz.saturating_mul(512).clamp(16_384, 524_288);
        let mut sweep_frame = clock.push_frame_sub_ticks(sweep_cap);
        let all_sat = if let Some(mut inc) =
            row_eval::IncrementalRows::from_model_widened_continuous(
                km,
                &init_vals,
                &mut sweep_frame,
            ) {
            if !inc.is_all_satisfied() {
                let _ = interval_sweep::sweep_in_place(
                    km,
                    base_trail.boxes(),
                    &mut init_vals,
                    &mut inc,
                    &metrics.obj_coeffs,
                    2,
                    &mut sweep_frame,
                );
            }
            let viol = inc.total_violated();
            if viol > 0 && best_partial.as_ref().is_none_or(|(bv, _)| viol < *bv) {
                best_partial = Some((viol, init_vals.clone()));
            }
            inc.is_all_satisfied()
        } else {
            false
        };
        let _ = sweep_frame.finish();

        if all_sat
            && let Some(cand) = verify::complete_and_verify_i64(
                km,
                &init_vals,
                lp_policy,
                heur::CandidateSource::Rounding,
                slot,
                cancel,
                clock,
            )?
        {
            return Ok(LockFixingOutcome::Candidate(cand));
        }
    }

    let mut prop = base_prop;
    let base_prop_mark = prop.mark();
    let mut guard_tracker = GuardCoverTracker::build(km, clock);
    let mut best_cand: Option<heur::PrimalCandidate> = None;
    let nnz_u64 = u64::try_from(km.total_nnz().max(1)).unwrap_or(1);
    let per_order_cap = nnz_u64.saturating_mul(2_048).clamp(1_048_576, 33_554_432);

    for cfg in ORDER_CONFIGS {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        if matches!(cfg.order, FixingOrder::ObjectiveWeighted) && !metrics.has_nonzero_int_cost {
            continue;
        }

        let mut ranked = rank_free_integers(km, st, &base_trail, &metrics, cfg.order);
        if ranked.is_empty() {
            continue;
        }
        let mut pos_of_col = vec![usize::MAX; ncols];
        for (idx, &c) in ranked.iter().enumerate() {
            if let Some(slot) = pos_of_col.get_mut(c) {
                *slot = idx;
            }
        }

        prop.rollback_to(base_prop_mark, &base_trail);
        let mut cur_trail = base_trail.clone();
        guard_tracker.reset_and_sync(&cur_trail);
        let prop_budget_sub_ticks = per_order_cap.max(
            u64::try_from(ranked.len().clamp(512, 4_096))
                .unwrap_or(512)
                .saturating_mul(2_048),
        );
        let mut prop_spent_sub_ticks = 0_u64;
        let mut prop_active = initial_prop_ok;
        clock.record(
            clock::CounterFamily::Polish,
            u64::try_from(ranked.len().div_ceil(16).max(1)).unwrap_or(1),
        );

        let mut stack: Vec<PropFrame> = Vec::new();
        let mut pos = 0_usize;
        let mut deepest_pos = 0_usize;
        let mut deepest_boxes = cur_trail.boxes().to_vec();

        {
            let mut order_frame = clock.push_frame_sub_ticks(per_order_cap);
            let o_clk = order_frame.clock_mut();

            while pos < ranked.len() {
                if o_clk.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
                    break;
                }
                if pos > deepest_pos {
                    deepest_pos = pos;
                    deepest_boxes = cur_trail.boxes().to_vec();
                }

                guard_tracker.sync_from_trail(&cur_trail);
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
                    }
                    forced_enable_val = Some(enable_val);
                }

                let Some(&col) = ranked.get(pos) else {
                    break;
                };
                let Some(spec) = km.columns().get(col) else {
                    pos = pos.saturating_add(1);
                    continue;
                };
                let Some(cbox) = cur_trail.box_of(spec.id) else {
                    pos = pos.saturating_add(1);
                    continue;
                };
                let (lo, hi) = verify::box_bounds_i64(&cbox);
                if lo >= hi {
                    pos = pos.saturating_add(1);
                    continue;
                }
                if !prop_active || prop_spent_sub_ticks >= prop_budget_sub_ticks {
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
                let prop_mark = prop.mark();
                let lit = trail::Literal::new(spec.id, side, val);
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

                match outcome {
                    PushOutcome::Ok => {
                        if can_complement {
                            stack.push(PropFrame {
                                pos,
                                col: spec.id,
                                side,
                                val,
                                trail_mark,
                                prop_mark,
                            });
                        }
                        pos = pos.saturating_add(1);
                    }
                    PushOutcome::BudgetExpired => {
                        cur_trail.rollback_to(trail_mark);
                        prop.rollback_to(prop_mark, &cur_trail);
                        break;
                    }
                    PushOutcome::Conflict => {
                        cur_trail.rollback_to(trail_mark);
                        prop.rollback_to(prop_mark, &cur_trail);

                        let cur_flipped = can_complement
                            && complement_literal(spec.id, side, val).is_some_and(|comp_lit| {
                                let f_tmark = cur_trail.mark();
                                let f_pmark = prop.mark();
                                let mut flip_ctx = PropStepCtx {
                                    cur_trail: &mut cur_trail,
                                    prop: &mut prop,
                                    st,
                                    level_id,
                                    prop_budget_sub_ticks,
                                    prop_spent_sub_ticks: &mut prop_spent_sub_ticks,
                                    clock: o_clk,
                                };
                                match try_push_and_propagate(&mut flip_ctx, comp_lit, None) {
                                    PushOutcome::Ok => true,
                                    PushOutcome::BudgetExpired => {
                                        cur_trail.rollback_to(f_tmark);
                                        prop.rollback_to(f_pmark, &cur_trail);
                                        prop_active = false;
                                        false
                                    }
                                    PushOutcome::Conflict => {
                                        cur_trail.rollback_to(f_tmark);
                                        prop.rollback_to(f_pmark, &cur_trail);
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

                        let mut unwound = false;
                        while let Some(prev) = stack.pop() {
                            cur_trail.rollback_to(prev.trail_mark);
                            prop.rollback_to(prev.prop_mark, &cur_trail);
                            if o_clk.is_frame_expired() || clock::CancelToken::any_cancelled(cancel)
                            {
                                break;
                            }
                            if let Some(comp_lit) =
                                complement_literal(prev.col, prev.side, prev.val)
                            {
                                let u_tmark = cur_trail.mark();
                                let u_pmark = prop.mark();
                                let mut unwind_ctx = PropStepCtx {
                                    cur_trail: &mut cur_trail,
                                    prop: &mut prop,
                                    st,
                                    level_id,
                                    prop_budget_sub_ticks,
                                    prop_spent_sub_ticks: &mut prop_spent_sub_ticks,
                                    clock: o_clk,
                                };
                                match try_push_and_propagate(&mut unwind_ctx, comp_lit, None) {
                                    PushOutcome::Ok => {
                                        pos = prev.pos;
                                        unwound = true;
                                        break;
                                    }
                                    PushOutcome::BudgetExpired => {
                                        cur_trail.rollback_to(u_tmark);
                                        prop.rollback_to(u_pmark, &cur_trail);
                                        prop_active = false;
                                        break;
                                    }
                                    PushOutcome::Conflict => {
                                        cur_trail.rollback_to(u_tmark);
                                        prop.rollback_to(u_pmark, &cur_trail);
                                    }
                                }
                            }
                        }

                        if !prop_active || !unwound {
                            break;
                        }
                    }
                }
            }
        }

        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            continue;
        }

        let _ = prop_active;
        let eval_boxes = if pos >= deepest_pos {
            cur_trail.boxes()
        } else {
            &deepest_boxes
        };
        let mut vals = seed_vals_from_boxes(km, st, &metrics.obj_coeffs, eval_boxes);

        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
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
            let _ = frame.finish();

            if viol > 0 && best_partial.as_ref().is_none_or(|(bv, _)| viol < *bv) {
                best_partial = Some((viol, vals.clone()));
            }
        } else {
            let _ = frame.finish();
        }

        if let Some(cand) = verify::complete_and_verify_i64(
            km,
            &vals,
            lp_policy,
            heur::CandidateSource::Rounding,
            slot,
            cancel,
            clock,
        )? {
            let better = best_cand
                .as_ref()
                .is_none_or(|prev| cand.objective < prev.objective);
            if better {
                best_cand = Some(cand);
                break;
            }
        }
    }

    if let Some(cand) = best_cand {
        return Ok(LockFixingOutcome::Candidate(cand));
    }
    if let Some((_, partial)) = best_partial {
        return Ok(LockFixingOutcome::Partial(partial));
    }

    Ok(LockFixingOutcome::Unsolved)
}

fn compute_order_metrics(km: &model::Model, clock: &mut clock::DetClock) -> OrderMetrics {
    let ncols = km.num_cols();
    let obj_coeffs = verify::objective_coeffs_i64(km);
    let mut unweighted_deg = vec![0_u64; ncols];
    let mut row_deg = vec![0_u64; ncols];
    let mut coupling_deg = vec![0_u64; ncols];
    let mut slack_score = vec![0_u64; ncols];
    let mut direct_cover_wt = vec![0_u64; ncols];
    let mut span_score = vec![0_u64; ncols];
    let mut pull = vec![0_i128; ncols];

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
    );

    let mut has_nonzero_int_cost = false;
    for (c, spec) in km.columns().iter().enumerate() {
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

    for (r_slot, row) in km.linear_rows().iter().enumerate() {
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
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(terms.len().div_ceil(16).max(1)).unwrap_or(1),
        );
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
        }
    }

    for (r_slot, _) in km.linear_rows().iter().enumerate() {
        let terms = km.linear_terms(r_slot);
        if terms.len() == 2
            && let (Some(t0), Some(t1)) = (terms.first(), terms.get(1))
        {
            let s0 = t0.column.slot();
            let s1 = t1.column.slot();
            let w0 = direct_cover_wt.get(s0).copied().unwrap_or(0);
            let w1 = direct_cover_wt.get(s1).copied().unwrap_or(0);
            if let Some(sp0) = span_score.get_mut(s0) {
                *sp0 = sp0.saturating_add(w1);
            }
            if let Some(sp1) = span_score.get_mut(s1) {
                *sp1 = sp1.saturating_add(w0);
            }
        }
    }

    for (c_slot, card) in km.cardinalities().iter().enumerate() {
        let dir: i128 = match card.sense {
            problem::constraint::CardinalitySense::AtLeast
            | problem::constraint::CardinalitySense::Equal => 1,
            problem::constraint::CardinalitySense::AtMost => -1,
        };
        let cols_slice = km.cardinality_columns(c_slot);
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

    for (ind_slot, ind) in km.indicators().iter().enumerate() {
        let terms = km.indicator_terms(ind_slot);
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
) -> Vec<usize> {
    let mut ranked: Vec<RankKey> = km
        .columns()
        .iter()
        .enumerate()
        .filter(|(_, spec)| spec.integrality == problem::column::Integrality::Integer)
        .filter(|(_, spec)| {
            base_trail
                .box_of(spec.id)
                .is_some_and(|cbox| cbox.fixed_value().is_none())
        })
        .map(|(c, spec)| {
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

            RankKey {
                primary_inv: u64::MAX.saturating_sub(primary),
                span_inv: u64::MAX.saturating_sub(span),
                coupling_inv: u64::MAX.saturating_sub(coupling),
                slack_inv: u64::MAX.saturating_sub(slack),
                row_deg_inv: u64::MAX.saturating_sub(rdeg),
                locks_inv: u64::MAX.saturating_sub(total_locks),
                pull_abs_inv: u128::MAX.saturating_sub(pull_abs),
                col_slot: c,
            }
        })
        .collect();

    ranked.sort_unstable();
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
    fn build(km: &model::Model, clock: &mut clock::DetClock) -> Self {
        let ncols = km.num_cols();
        let cols = km.columns();
        let mut degs = vec![0_usize; ncols];
        for (c, spec) in cols.iter().enumerate() {
            if let Some(d) = degs.get_mut(c) {
                *d = km.col_linear_entries(spec.id).len();
            }
        }

        let mut col_guard: Vec<Option<(i64, usize, i64)>> = vec![None; ncols];
        let mut best_hub_deg = vec![0_usize; ncols];
        let mut scan_ops = ncols;

        for (r_slot, row) in km.linear_rows().iter().enumerate() {
            let terms = km.linear_terms(r_slot);
            if terms.len() != 2 {
                continue;
            }
            scan_ops = scan_ops.saturating_add(2);
            if let Some((x_col, x_en, u_col, u_en)) =
                extract_binary_vub_guard(cols, terms, row.range, &degs)
            {
                let u_deg = degs.get(u_col).copied().unwrap_or(0);
                if u_deg > best_hub_deg.get(x_col).copied().unwrap_or(0)
                    && let Some(bd) = best_hub_deg.get_mut(x_col)
                    && let Some(slot) = col_guard.get_mut(x_col)
                {
                    *bd = u_deg;
                    *slot = Some((x_en, u_col, u_en));
                }
            }
        }

        let mut hub_enable_val: Vec<Option<i64>> = vec![None; ncols];
        let mut hub_rows: Vec<Vec<usize>> = vec![Vec::new(); ncols];
        let mut num_tracked = 0_usize;

        for (r_slot, row) in km.linear_rows().iter().enumerate() {
            let (lo_r, _) = row.range.bounds();
            if !lo_r.is_some_and(|l| l > 0) {
                continue;
            }
            let terms = km.linear_terms(r_slot);
            scan_ops = scan_ops.saturating_add(terms.len());
            let mut tracked_idx: Option<usize> = None;
            for term in terms {
                let x_col = term.column.slot();
                let Some((x_en, u_col, u_en)) = col_guard.get(x_col).copied().flatten() else {
                    continue;
                };
                let pushes_up = (term.coeff > 0 && x_en == 1) || (term.coeff < 0 && x_en == 0);
                if !pushes_up {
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
                let tr = *tracked_idx.get_or_insert_with(|| {
                    let id = num_tracked;
                    num_tracked = num_tracked.saturating_add(1);
                    id
                });
                if let Some(list) = hub_rows.get_mut(u_col) {
                    list.push(tr);
                }
            }
        }

        let mut hub_cols = Vec::new();
        for (u, list) in hub_rows.iter_mut().enumerate() {
            list.sort_unstable();
            list.dedup();
            if list.len() < 2 {
                list.clear();
                if let Some(ev) = hub_enable_val.get_mut(u) {
                    *ev = None;
                }
            } else {
                hub_cols.push(u);
                scan_ops = scan_ops.saturating_add(list.len());
            }
        }

        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(scan_ops.div_ceil(16).max(1)).unwrap_or(1),
        );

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

    fn reset_and_sync(&mut self, base_trail: &trail::Trail) {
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
    }

    fn sync_from_trail(&mut self, cur_trail: &trail::Trail) {
        if self.hub_cols.is_empty() {
            return;
        }
        let entries = cur_trail.entries();
        if entries.len() < self.synced_entries {
            let target = entries.len().max(self.base_entries_len);
            while let Some(&(e_idx, tr)) = self.undo_log.last() {
                if e_idx < target {
                    break;
                }
                self.undo_log.pop();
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
                if let Some(ha) = self.hub_active.get_mut(u) {
                    *ha = false;
                }
            }
            self.synced_entries = target;
        }

        for e_idx in self.synced_entries..entries.len() {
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

fn extract_binary_vub_guard(
    cols: &[model::ColumnSpec],
    terms: &[model::CsrTerm],
    range: domain::Range,
    degs: &[usize],
) -> Option<(usize, i64, usize, i64)> {
    let (Some(t0), Some(t1)) = (terms.first(), terms.get(1)) else {
        return None;
    };
    let c0 = t0.column.slot();
    let c1 = t1.column.slot();
    if c0 == c1
        || !cols.get(c0).is_some_and(|s| s.binary)
        || !cols.get(c1).is_some_and(|s| s.binary)
    {
        return None;
    }
    let (lo, hi) = range.bounds();
    let in_range =
        |v: i128| lo.is_none_or(|l| v >= i128::from(l)) && hi.is_none_or(|h| v <= i128::from(h));

    let d0 = degs.get(c0).copied().unwrap_or(0);
    let d1 = degs.get(c1).copied().unwrap_or(0);
    let (x_col, ax, u_col, au) = if d1 > d0 {
        (c0, i128::from(t0.coeff), c1, i128::from(t1.coeff))
    } else if d0 > d1 {
        (c1, i128::from(t1.coeff), c0, i128::from(t0.coeff))
    } else {
        return None;
    };

    for u_off in [0_i64, 1_i64] {
        let u_on = 1 - u_off;
        let off_v0 = in_range(au * i128::from(u_off));
        let off_v1 = in_range(ax + au * i128::from(u_off));
        let on_v0 = in_range(au * i128::from(u_on));
        let on_v1 = in_range(ax + au * i128::from(u_on));
        if on_v0 && on_v1 && off_v0 != off_v1 {
            let x_enable = if off_v0 { 1 } else { 0 };
            return Some((x_col, x_enable, u_col, u_on));
        }
    }

    None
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

    use crate::kernel::model;
    use crate::policy;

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
}
