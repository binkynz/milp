//! Two-opt escapes, objective polishing, and out-of-range integer perturbation.

use milp_core::{clock, problem};
use milp_model::kernel::model;

use super::scoring;
use super::seed;
use crate::{row_eval, verify};

impl<'a> super::WalkSatState<'a> {
    pub(super) fn try_two_opt_escape(
        &mut self,
        max_pairs: usize,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        if self.scratch.eq_zeros.is_none() {
            self.scratch.eq_zeros = Some(seed::collect_eq_zeros(
                self.prob.km,
                &self.vals,
                &self.inc,
                frame,
            ));
        }
        let Some(eq_zeros) = self.scratch.eq_zeros.as_ref() else {
            return false;
        };
        if eq_zeros.rows.is_empty() {
            return false;
        }
        let mut checked = 0_usize;
        let mut pair_scan_ops = 0_u64;
        for &(_row, start, len) in &eq_zeros.rows {
            let Some(row_entries) = eq_zeros.entries.get(start..start.saturating_add(len)) else {
                continue;
            };
            for (i, &(c_a, a_coeff)) in row_entries.iter().enumerate() {
                for &(c_b, b_coeff) in row_entries.get(i.saturating_add(1)..).unwrap_or(&[]) {
                    if checked >= max_pairs || frame.is_expired() {
                        if pair_scan_ops > 0 {
                            frame.record(clock::CounterFamily::Polish, pair_scan_ops);
                        }
                        return false;
                    }
                    pair_scan_ops = pair_scan_ops.saturating_add(1);
                    if pair_scan_ops >= 64 {
                        frame.record(clock::CounterFamily::Polish, pair_scan_ops);
                        pair_scan_ops = 0;
                    }
                    if a_coeff != b_coeff && a_coeff != -b_coeff {
                        continue;
                    }
                    checked += 1;
                    frame.record(
                        clock::CounterFamily::Polish,
                        scoring::column_touches(self.prob.km, c_a)
                            .saturating_add(scoring::column_touches(self.prob.km, c_b)),
                    );

                    let old_a = self.vals.get(c_a).copied().unwrap_or(0);
                    let old_b = self.vals.get(c_b).copied().unwrap_or(0);
                    let new_a = old_a.saturating_add(1);
                    let step_b = if a_coeff == b_coeff { -1_i64 } else { 1_i64 };
                    let new_b = old_b.saturating_add(step_b);
                    let ok_a =
                        self.prob.boxes.get(c_a).is_some_and(|bx| {
                            verify::in_endpoint_box_i64(bx.lower, bx.upper, new_a)
                        });
                    let ok_b =
                        self.prob.boxes.get(c_b).is_some_and(|bx| {
                            verify::in_endpoint_box_i64(bx.lower, bx.upper, new_b)
                        });
                    if !ok_a || !ok_b {
                        continue;
                    }

                    let dv_a = self.inc.delta_weighted_violation(
                        self.prob.km,
                        c_a,
                        old_a,
                        new_a,
                        &self.penalty.lin_weights,
                    );
                    if let Some(sa) = self.vals.get_mut(c_a) {
                        *sa = new_a;
                    }
                    self.inc
                        .update_column(self.prob.km, c_a, old_a, new_a, &self.vals, frame);
                    let dv_b = self.inc.delta_weighted_violation(
                        self.prob.km,
                        c_b,
                        old_b,
                        new_b,
                        &self.penalty.lin_weights,
                    );
                    let do_a = row_eval::IncrementalRows::delta_objective(
                        self.prob.obj_coeffs,
                        c_a,
                        old_a,
                        new_a,
                    );
                    let do_b = row_eval::IncrementalRows::delta_objective(
                        self.prob.obj_coeffs,
                        c_b,
                        old_b,
                        new_b,
                    );

                    let dv = dv_a.saturating_add(dv_b);
                    let d_obj = do_a.saturating_add(do_b);
                    if dv < 0 || (dv == 0 && d_obj < 0) {
                        if let Some(sb) = self.vals.get_mut(c_b) {
                            *sb = new_b;
                        }
                        self.inc
                            .update_column(self.prob.km, c_b, old_b, new_b, &self.vals, frame);
                        if let Some(ref mut cut) = self.penalty.cutoff {
                            let oc_a = self.prob.obj_coeffs.get(c_a).copied().unwrap_or(0);
                            let oc_b = self.prob.obj_coeffs.get(c_b).copied().unwrap_or(0);
                            cut.act = cut.act.saturating_add(i128::from(oc_a)).saturating_add(
                                i128::from(oc_b).saturating_mul(i128::from(step_b)),
                            );
                        }
                        let rel_a = self.reland_col(c_a);
                        let rel_b = self.reland_col(c_b);
                        frame.record(
                            clock::CounterFamily::Polish,
                            rel_a.saturating_add(rel_b).saturating_add(pair_scan_ops),
                        );
                        return true;
                    }

                    if let Some(sa) = self.vals.get_mut(c_a) {
                        *sa = old_a;
                    }
                    self.inc
                        .update_column(self.prob.km, c_a, new_a, old_a, &self.vals, frame);
                }
            }
        }

        frame.record(clock::CounterFamily::Polish, pair_scan_ops.max(1));

        false
    }

    /// Polishes the current feasible point and returns a copy of it, charging both copies.
    ///
    /// Runs single-column objective descent, then equality two-opt descent. From a feasible
    /// state both only accept moves that keep every row satisfied and strictly lower the
    /// objective, so the point stays within any objective cutoff and the descent terminates
    /// (every probe is charged). Like the single-column polish, the two-opt descent runs in its
    pub(super) fn polish_budget_cap(
        km: &model::Model,
        frame: &clock::ClockFrame<'_>,
    ) -> clock::QuantizedCap {
        let nnz_wu = u64::try_from(km.total_nnz().max(1))
            .unwrap_or(u64::MAX)
            .saturating_mul(2);
        let col_wu = u64::try_from(km.num_cols().max(1)).unwrap_or(u64::MAX) / 4;
        let scaled = clock::DetClock::work_units_to_sub_ticks(nnz_wu.max(col_wu).max(2_048));
        let cap_sub = frame
            .budget_remaining_sub_ticks()
            .map_or(scaled, |rem| scaled.min((rem / 4).max(1)))
            .max(1);
        clock::QuantizedCap::from_sub_ticks(cap_sub)
    }

    /// Runs single-column objective descent, then equality two-opt descent. From a feasible
    /// state both only accept moves that keep every row satisfied and strictly lower the
    /// objective, so the point stays within any objective cutoff and the descent terminates
    /// (every probe is charged). Both stages operate in model-scaled `DetClock` sub-frames.
    pub(super) fn polished_feasible_copy(
        &mut self,
        max_two_opt_pairs: usize,
        cancel: Option<&clock::CancelToken>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Vec<i64> {
        scoring::charge_dense_scan(frame, self.vals.len());
        let before = self.vals.clone();
        self.polish_feasible_objective(cancel, frame);
        let mut d_frame = frame.push_frame(Self::polish_budget_cap(self.prob.km, frame));
        while self.total_violated() == 0
            && !d_frame.is_expired()
            && !clock::CancelToken::any_cancelled(cancel)
        {
            if !self.try_two_opt_escape(max_two_opt_pairs, &mut d_frame) {
                break;
            }
        }
        let _ = d_frame.finish();
        if self.total_violated() == 0 {
            scoring::charge_dense_scan(frame, self.vals.len());
            self.vals.clone()
        } else {
            before
        }
    }

    pub(super) fn polish_feasible_objective(
        &mut self,
        cancel: Option<&clock::CancelToken>,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        if self.inc.total_violated() != 0 {
            return;
        }
        let mut p_frame = frame.push_frame(Self::polish_budget_cap(self.prob.km, frame));
        // Every row is satisfied and every learned weight is at least 1, so a weighted delta of
        // zero under `lin_weights` is exactly "no row becomes violated"; this avoids an `O(rows)`
        // unit-weight table per call.
        for _pass in 0..2 {
            let mut improved = false;
            let mut scan_ops = 0_u64;
            for col in 0..self.prob.km.num_cols() {
                scan_ops = scan_ops.saturating_add(1);
                if scan_ops >= 64 {
                    p_frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
                    scan_ops = 0;
                }
                if p_frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                    if scan_ops > 0 {
                        p_frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));
                    }
                    let _ = p_frame.finish();
                    return;
                }
                if !self.penalty.scores.is_movable(col) {
                    continue;
                }
                let cost = self.prob.obj_coeffs.get(col).copied().unwrap_or(0);
                if cost == 0 {
                    continue;
                }
                let Some(spec) = self.prob.km.columns().get(col) else {
                    continue;
                };
                if spec.integrality != problem::column::Integrality::Integer {
                    continue;
                }
                let mut has_untracked_row = false;
                for e in self.prob.km.col_linear_entries(spec.id) {
                    scan_ops = scan_ops.saturating_add(1);
                    if scan_ops >= 64 {
                        p_frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8));
                        scan_ops = 0;
                        if p_frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                            let _ = p_frame.finish();
                            return;
                        }
                    }
                    if self.inc.is_linear_active(e.row_slot)
                        && self.inc.linear_activity(e.row_slot).is_none()
                    {
                        has_untracked_row = true;
                        break;
                    }
                }
                if has_untracked_row {
                    continue;
                }
                let Some(cbox) = self.prob.boxes.get(col) else {
                    continue;
                };
                let (blo, bhi) = verify::box_bounds_i64(cbox);
                let cur = self.vals.get(col).copied().unwrap_or(blo);
                let extreme = if cost > 0 { blo } else { bhi };
                let step = if cost > 0 {
                    cur.saturating_sub(1).clamp(blo, bhi)
                } else {
                    cur.saturating_add(1).clamp(blo, bhi)
                };
                for cand in [extreme, step] {
                    if cand == cur {
                        continue;
                    }
                    let dv = self.inc.delta_weighted_violation(
                        self.prob.km,
                        col,
                        cur,
                        cand,
                        &self.penalty.lin_weights,
                    );
                    p_frame.record(
                        clock::CounterFamily::Polish,
                        scoring::column_touches(self.prob.km, col),
                    );
                    if dv == 0 {
                        if let Some(slot_ref) = self.vals.get_mut(col) {
                            *slot_ref = cand;
                        }
                        self.inc.update_column(
                            self.prob.km,
                            col,
                            cur,
                            cand,
                            &self.vals,
                            &mut p_frame,
                        );
                        if let Some(ref mut cut) = self.penalty.cutoff {
                            let shift = i128::from(cand) - i128::from(cur);
                            cut.act = cut
                                .act
                                .saturating_add(i128::from(cost).saturating_mul(shift));
                        }
                        self.reland_after_move(col, &mut p_frame);
                        improved = true;
                        break;
                    }
                }
            }
            if scan_ops > 0 {
                p_frame.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));
            }
            if !improved {
                break;
            }
        }
        let _ = p_frame.finish();
    }

    pub(super) fn perturb_out_of_int_assignment(
        &mut self,
        mixed_int_cols_cache: &mut Option<Vec<usize>>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let pool = mixed_int_cols_cache.get_or_insert_with(|| {
            seed::collect_mixed_int_columns(self.prob.km, &self.penalty.scores, frame)
        });
        if pool.is_empty() {
            return false;
        }
        let target_flips = (pool.len() / 8).max(1).min(pool.len());
        let perturb_cap = clock::DetClock::work_units_to_sub_ticks(
            u64::try_from(pool.len().max(1))
                .unwrap_or(1)
                .saturating_mul(16)
                .max(1_024),
        );
        let mut pframe = frame.push_frame_sub_ticks(perturb_cap);
        self.scratch.visited.reset();
        let mut chosen_cols = Vec::with_capacity(target_flips);
        let max_draws = target_flips.saturating_mul(4).max(pool.len().min(32));
        let mut draw_ops = 0_u64;
        for _ in 0..max_draws {
            if chosen_cols.len() >= target_flips || pframe.is_expired() {
                break;
            }
            draw_ops = draw_ops.saturating_add(1);
            if draw_ops >= 16 {
                pframe.record(clock::CounterFamily::Scan, draw_ops.div_ceil(8));
                draw_ops = 0;
            }
            let idx = usize::try_from(rng.next_bounded(pool.len() as u64)).unwrap_or(0);
            if let Some(&c) = pool.get(idx)
                && self.scratch.visited.insert(c)
            {
                chosen_cols.push(c);
            }
        }
        if draw_ops > 0 {
            pframe.record(clock::CounterFamily::Scan, draw_ops.div_ceil(8).max(1));
        }
        if chosen_cols.is_empty() && !pframe.is_expired() {
            for &c in pool.iter().take(target_flips) {
                chosen_cols.push(c);
            }
        }

        let mut moved_any = false;
        for c in chosen_cols {
            if moved_any && pframe.is_expired() {
                break;
            }
            let Some(cbox) = self.prob.boxes.get(c) else {
                continue;
            };
            let (blo, bhi) = verify::box_bounds_i64(cbox);
            if blo >= bhi {
                continue;
            }
            let old_val = self.vals.get(c).copied().unwrap_or(blo);
            let new_val = if bhi.saturating_sub(blo) == 1 {
                if old_val == blo { bhi } else { blo }
            } else if old_val <= blo {
                old_val.saturating_add(1).min(bhi)
            } else if old_val >= bhi {
                old_val.saturating_sub(1).max(blo)
            } else if rng.next_bounded(2) == 0 {
                old_val.saturating_add(1).min(bhi)
            } else {
                old_val.saturating_sub(1).max(blo)
            };
            if new_val == old_val {
                continue;
            }
            moved_any |= self.apply_value_move(c, old_val, new_val, &mut pframe);
        }
        let _ = pframe.finish();
        if moved_any && self.total_violated() > 0 && !frame.is_expired() {
            self.bump_violated_weights(frame);
        }

        moved_any
    }
}
