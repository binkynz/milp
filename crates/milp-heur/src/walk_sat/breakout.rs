//! Breakout weight repair loops for near-feasible integer assignments.

use milp_core::{clock, problem};
use milp_model::kernel::{model, trail};

use super::scoring;
use crate::{row_eval, verify};

pub(super) fn breakout_weighted_penalty(
    inc: &row_eval::IncrementalRows,
    lin_weights: &[u64],
) -> u128 {
    let mut total = 0_u128;
    for &r in inc.violated_linear_rows() {
        let w = u128::from(lin_weights.get(r).copied().unwrap_or(1));
        total = total.saturating_add(w.saturating_mul(inc.linear_row_violation(r).max(1)));
    }
    let extra = inc
        .violated_indicator_rows()
        .len()
        .saturating_add(inc.violated_cardinality_rows().len());
    total.saturating_add(u128::try_from(extra).unwrap_or(u128::MAX))
}

pub(super) struct BreakoutTarget<'a> {
    pub(super) km: &'a model::Model,
    pub(super) boxes: &'a [trail::ColBox],
    pub(super) obj_coeffs: &'a [i64],
    /// Setup sweeps of work without a 1% penalty drop that end the repair.
    pub(super) idle_sweeps: u64,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

pub(super) fn run_breakout_repair(
    target: &BreakoutTarget<'_>,
    seed_vals: &[i64],
    cap_sub_ticks: u64,
    clock: &mut clock::DetClock,
) -> Option<Vec<i64>> {
    let (km, boxes) = (target.km, target.boxes);
    let mut frame = clock.push_frame_sub_ticks(cap_sub_ticks.max(1));
    let mut values: Vec<i64> = boxes
        .iter()
        .enumerate()
        .map(|(i, b)| {
            verify::clamp_i64_to_box(b.lower, b.upper, seed_vals.get(i).copied().unwrap_or(0))
        })
        .collect();
    let Some(mut inc) =
        row_eval::IncrementalRows::from_model_widened_continuous(km, &values, &mut frame)
    else {
        let _ = frame.finish();
        return None;
    };
    let out = run_breakout_repair_with_rows(target, &mut values, &mut inc, &mut frame);
    let _ = frame.finish();

    out
}

pub(super) fn run_breakout_repair_with_rows(
    target: &BreakoutTarget<'_>,
    values: &mut [i64],
    inc: &mut row_eval::IncrementalRows,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<Vec<i64>> {
    let km = target.km;
    let boxes = target.boxes;
    let obj_coeffs = target.obj_coeffs;
    let cancel = target.cancel;
    // Weight table and initial best-point copy.
    scoring::charge_dense_scan(frame, km.num_linear().saturating_add(values.len()));
    let mut lin_weights = vec![1_u64; km.num_linear()];
    let mut best_viols = inc.total_violated();
    let mut best_values = values.to_vec();
    let mut best_penalty = breakout_weighted_penalty(inc, &lin_weights);
    // The O(nnz) row build and weight table are the repair's sweep: idleness is priced in
    // them, never in the remaining budget, so leftover budget does not stretch a plateau.
    let breakout_idle_work = frame
        .elapsed_sub_ticks()
        .max(1)
        .saturating_mul(target.idle_sweeps.max(1));
    let mut last_penalty_improve_sub = frame.elapsed_sub_ticks();

    while !frame.is_expired() && !clock::CancelToken::any_cancelled(cancel) {
        if best_viols == 0 {
            let mut polish_inc =
                row_eval::IncrementalRows::from_model_widened_continuous(km, &best_values, frame);
            if let Some(ref mut p_inc) = polish_inc {
                let mut polish_scan = 0_u64;
                for (col, spec) in km.columns().iter().enumerate() {
                    polish_scan = polish_scan.saturating_add(1);
                    if polish_scan >= 64 {
                        frame.record(clock::CounterFamily::Scan, polish_scan.div_ceil(8));
                        polish_scan = 0;
                    }
                    if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                        break;
                    }
                    if spec.integrality != problem::column::Integrality::Integer {
                        continue;
                    }
                    let cost = obj_coeffs.get(col).copied().unwrap_or(0);
                    if cost == 0 {
                        continue;
                    }
                    let Some(cbox) = boxes.get(col) else {
                        continue;
                    };
                    let (blo, bhi) = verify::box_bounds_i64(cbox);
                    if blo >= bhi {
                        continue;
                    }
                    let cur = best_values.get(col).copied().unwrap_or(blo);
                    let target_v = if cost > 0 { blo } else { bhi };
                    if target_v != cur {
                        let dv =
                            p_inc.delta_weighted_violation(km, col, cur, target_v, &lin_weights);
                        let deg = u64::try_from(km.col_linear_entries(spec.id).len()).unwrap_or(1);
                        frame.record(clock::CounterFamily::Polish, deg.max(1));
                        if dv <= 0 {
                            if let Some(cell) = best_values.get_mut(col) {
                                *cell = target_v;
                            }
                            p_inc.update_column(km, col, cur, target_v, &best_values, frame);
                            if !p_inc.is_all_satisfied() {
                                if let Some(cell) = best_values.get_mut(col) {
                                    *cell = cur;
                                }
                                p_inc.update_column(km, col, target_v, cur, &best_values, frame);
                            }
                        }
                    }
                }
                if polish_scan > 0 {
                    frame.record(clock::CounterFamily::Scan, polish_scan.div_ceil(8).max(1));
                }
            }
            return Some(best_values);
        }

        let mut improved_round = false;
        let mut any_movable_candidate = false;
        let mut round_scan_ops = 0_u64;
        let viol_lin = inc.violated_linear_rows().to_vec();
        for r_slot in viol_lin {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            round_scan_ops = round_scan_ops.saturating_add(1);
            if round_scan_ops >= 64 {
                frame.record(clock::CounterFamily::Scan, round_scan_ops.div_ceil(8));
                round_scan_ops = 0;
            }
            if inc.linear_row_violation(r_slot) == 0 {
                continue;
            }
            let Some(r_act) = inc.linear_activity(r_slot) else {
                continue;
            };
            let (r_lo_opt, _) = inc.linear_range(r_slot);
            let r_lo = r_lo_opt.unwrap_or(i128::MIN);
            for term in km.linear_terms(r_slot) {
                if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                    break;
                }
                round_scan_ops = round_scan_ops.saturating_add(1);
                if round_scan_ops >= 64 {
                    frame.record(clock::CounterFamily::Scan, round_scan_ops.div_ceil(8));
                    round_scan_ops = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
                if term.coeff == 0 {
                    continue;
                }
                let col = term.column.slot();
                let Some(spec) = km.columns().get(col) else {
                    continue;
                };
                if spec.integrality != problem::column::Integrality::Integer {
                    continue;
                }
                let Some(cbox) = boxes.get(col) else {
                    continue;
                };
                let (blo, bhi) = verify::box_bounds_i64(cbox);
                if blo >= bhi {
                    continue;
                }
                let cur = values.get(col).copied().unwrap_or(blo);
                let step = if r_act < r_lo {
                    if term.coeff > 0 { 1_i64 } else { -1_i64 }
                } else if term.coeff > 0 {
                    -1_i64
                } else {
                    1_i64
                };
                let cand_val = cur.saturating_add(step).clamp(blo, bhi);
                if cand_val == cur {
                    continue;
                }
                any_movable_candidate = true;
                let dv = inc.delta_weighted_violation(km, col, cur, cand_val, &lin_weights);
                frame.record(
                    clock::CounterFamily::Polish,
                    scoring::column_touches(km, col),
                );
                if dv < 0 {
                    if let Some(cell) = values.get_mut(col) {
                        *cell = cand_val;
                    }
                    inc.update_column(km, col, cur, cand_val, values, frame);
                    improved_round = true;
                    let new_viols = inc.total_violated();
                    if new_viols < best_viols {
                        best_viols = new_viols;
                        scoring::charge_dense_scan(frame, values.len());
                        best_values = values.to_vec();
                    }
                }
            }
        }

        let viol_ind = inc.violated_indicator_rows().to_vec();
        for ind_slot in viol_ind {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            round_scan_ops = round_scan_ops.saturating_add(1);
            if round_scan_ops >= 64 {
                frame.record(clock::CounterFamily::Scan, round_scan_ops.div_ceil(8));
                round_scan_ops = 0;
            }
            let Some(ind) = km.indicators().get(ind_slot) else {
                continue;
            };
            let lit_col = ind.literal.slot();
            if let Some(cbox) = boxes.get(lit_col) {
                let (blo, bhi) = verify::box_bounds_i64(cbox);
                if blo < bhi {
                    any_movable_candidate = true;
                    let cur = values.get(lit_col).copied().unwrap_or(blo);
                    let flip = if cur == blo { bhi } else { blo };
                    let dv = inc.delta_weighted_violation(km, lit_col, cur, flip, &lin_weights);
                    frame.record(
                        clock::CounterFamily::Polish,
                        scoring::column_touches(km, lit_col),
                    );
                    if dv < 0 {
                        if let Some(cell) = values.get_mut(lit_col) {
                            *cell = flip;
                        }
                        inc.update_column(km, lit_col, cur, flip, values, frame);
                        improved_round = true;
                        let new_viols = inc.total_violated();
                        if new_viols < best_viols {
                            best_viols = new_viols;
                            scoring::charge_dense_scan(frame, values.len());
                            best_values = values.to_vec();
                        }
                    }
                }
            }
            for term in km.indicator_terms(ind_slot) {
                if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                    break;
                }
                round_scan_ops = round_scan_ops.saturating_add(1);
                if round_scan_ops >= 64 {
                    frame.record(clock::CounterFamily::Scan, round_scan_ops.div_ceil(8));
                    round_scan_ops = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
                if term.coeff == 0 {
                    continue;
                }
                let col = term.column.slot();
                let Some(spec) = km.columns().get(col) else {
                    continue;
                };
                if spec.integrality != problem::column::Integrality::Integer {
                    continue;
                }
                let Some(cbox) = boxes.get(col) else {
                    continue;
                };
                let (blo, bhi) = verify::box_bounds_i64(cbox);
                if blo >= bhi {
                    continue;
                }
                let cur = values.get(col).copied().unwrap_or(blo);
                for delta in [-1_i64, 1_i64] {
                    let cand_val = cur.saturating_add(delta).clamp(blo, bhi);
                    if cand_val == cur {
                        continue;
                    }
                    any_movable_candidate = true;
                    let dv = inc.delta_weighted_violation(km, col, cur, cand_val, &lin_weights);
                    frame.record(
                        clock::CounterFamily::Polish,
                        scoring::column_touches(km, col),
                    );
                    if dv < 0 {
                        if let Some(cell) = values.get_mut(col) {
                            *cell = cand_val;
                        }
                        inc.update_column(km, col, cur, cand_val, values, frame);
                        improved_round = true;
                        let new_viols = inc.total_violated();
                        if new_viols < best_viols {
                            best_viols = new_viols;
                            scoring::charge_dense_scan(frame, values.len());
                            best_values = values.to_vec();
                        }
                        break;
                    }
                }
            }
        }

        let viol_card = inc.violated_cardinality_rows().to_vec();
        for card_slot in viol_card {
            if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            round_scan_ops = round_scan_ops.saturating_add(1);
            if round_scan_ops >= 64 {
                frame.record(clock::CounterFamily::Scan, round_scan_ops.div_ceil(8));
                round_scan_ops = 0;
            }
            for col_id in km.cardinality_columns(card_slot) {
                if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                    break;
                }
                round_scan_ops = round_scan_ops.saturating_add(1);
                if round_scan_ops >= 64 {
                    frame.record(clock::CounterFamily::Scan, round_scan_ops.div_ceil(8));
                    round_scan_ops = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
                let col = col_id.slot();
                let Some(cbox) = boxes.get(col) else {
                    continue;
                };
                let (blo, bhi) = verify::box_bounds_i64(cbox);
                if blo >= bhi {
                    continue;
                }
                any_movable_candidate = true;
                let cur = values.get(col).copied().unwrap_or(blo);
                let flip = if cur == blo { bhi } else { blo };
                let dv = inc.delta_weighted_violation(km, col, cur, flip, &lin_weights);
                frame.record(
                    clock::CounterFamily::Polish,
                    scoring::column_touches(km, col),
                );
                if dv < 0 {
                    if let Some(cell) = values.get_mut(col) {
                        *cell = flip;
                    }
                    inc.update_column(km, col, cur, flip, values, frame);
                    improved_round = true;
                    let new_viols = inc.total_violated();
                    if new_viols < best_viols {
                        best_viols = new_viols;
                        scoring::charge_dense_scan(frame, values.len());
                        best_values = values.to_vec();
                    }
                }
            }
        }
        frame.record(
            clock::CounterFamily::Scan,
            round_scan_ops.div_ceil(8).max(1),
        );

        if !improved_round && !any_movable_candidate {
            break;
        }

        if !improved_round {
            let mut need_halve = false;
            let mut scan_ops = 0_u64;
            let viol_len = inc.violated_linear_rows().len();
            for idx in 0..viol_len {
                scan_ops += 1;
                if scan_ops >= 64 {
                    frame.record(clock::CounterFamily::Scan, 64);
                    scan_ops = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
                let Some(&r) = inc.violated_linear_rows().get(idx) else {
                    continue;
                };
                if let Some(w) = lin_weights.get_mut(r) {
                    *w = w.saturating_add(1);
                    if *w >= super::JUMP_WEIGHT_CAP {
                        need_halve = true;
                    }
                }
            }
            if scan_ops > 0 {
                frame.record(clock::CounterFamily::Scan, scan_ops);
            }
            if need_halve {
                scoring::charge_dense_scan(frame, lin_weights.len());
                for w in &mut lin_weights {
                    *w = (*w / 2).max(1);
                }
            }
        }

        let penalty_scan =
            u64::try_from(inc.violated_linear_rows().len().div_ceil(16)).unwrap_or(1);
        if penalty_scan > 0 {
            frame.record(clock::CounterFamily::Scan, penalty_scan);
        }
        let cur_p = breakout_weighted_penalty(inc, &lin_weights);
        let now_sub = frame.elapsed_sub_ticks();
        if cur_p.saturating_mul(100) < best_penalty.saturating_mul(99) {
            best_penalty = cur_p;
            last_penalty_improve_sub = now_sub;
        } else if now_sub.saturating_sub(last_penalty_improve_sub) >= breakout_idle_work {
            break;
        }
    }

    if best_viols == 0 {
        Some(best_values)
    } else {
        None
    }
}
