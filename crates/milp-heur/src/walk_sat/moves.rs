//! Incremental move application, breakout weight updates, and hub cover maintenance.

use milp_core::clock;

use super::rows;
use super::scoring;
use super::seed;
use crate::verify;

impl<'a> super::WalkSatState<'a> {
    pub(super) fn total_violated(&self) -> usize {
        self.inc.total_violated().saturating_add(usize::from(
            self.penalty
                .cutoff
                .is_some_and(rows::CutoffRow::is_violated),
        ))
    }

    pub(super) fn weighted_penalty(&self, frame: &mut clock::ClockFrame<'_>) -> u128 {
        scoring::charge_dense_scan(frame, self.inc.violated_linear_rows().len());
        let mut pen = 0_u128;
        for &r in self.inc.violated_linear_rows() {
            let w = u128::from(self.penalty.lin_weights.get(r).copied().unwrap_or(1));
            pen = pen.saturating_add(w.saturating_mul(self.inc.linear_row_violation(r)));
        }
        pen = pen.saturating_add(
            u128::try_from(self.inc.violated_indicator_rows().len()).unwrap_or(0) * 16,
        );
        pen = pen.saturating_add(
            u128::try_from(self.inc.violated_cardinality_rows().len()).unwrap_or(0) * 16,
        );
        if let Some(cut) = self.penalty.cutoff
            && cut.is_violated()
        {
            pen = pen
                .saturating_add(u128::from(cut.weight).saturating_mul(cut.violation_at(cut.act)));
        }
        pen
    }

    pub(super) fn reland_col(&mut self, col: usize) -> u64 {
        let Some(cbox) = self.prob.boxes.get(col) else {
            self.penalty.scores.set_score(col, None, 0);
            return 1;
        };
        let cur_val = self.vals.get(col).copied().unwrap_or(0);
        let view = rows::ScoreView {
            km: self.prob.km,
            inc: &self.inc,
            lin_weights: &self.penalty.lin_weights,
            obj_coeffs: self.prob.obj_coeffs,
            cutoff: self.penalty.cutoff,
        };
        self.penalty.scores.reland(&view, col, cur_val, cbox)
    }

    pub(super) fn apply_jump_move(
        &mut self,
        col: usize,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let Some(shift) = self.penalty.scores.landings.get(col).copied().flatten() else {
            return false;
        };
        let cur_val = self.vals.get(col).copied().unwrap_or(0);
        let Ok(moved_i64) = i64::try_from(i128::from(cur_val).saturating_add(shift)) else {
            self.penalty.scores.set_score(col, None, 0);
            return false;
        };
        let new_val = match self.prob.boxes.get(col) {
            Some(cbox) => verify::clamp_i64_to_box(cbox.lower, cbox.upper, moved_i64),
            None => return false,
        };
        if new_val == cur_val {
            self.penalty.scores.set_score(col, None, 0);
            return false;
        }
        self.apply_value_move(col, cur_val, new_val, frame)
    }

    /// Moves `col` from `cur_val` to `new_val`, updating row activities and every neighbour's
    /// jump score incrementally, then relands `col` and its indicator/cardinality neighbours.
    pub(super) fn apply_value_move(
        &mut self,
        col: usize,
        cur_val: i64,
        new_val: i64,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let exact_shift = i128::from(new_val) - i128::from(cur_val);
        let Some(col_id) = self.prob.km.columns().get(col).map(|s| s.id) else {
            return false;
        };

        let has_ind_card =
            !self.prob.km.indicators().is_empty() || !self.prob.km.cardinalities().is_empty();
        let mut skipped_ind_card = std::mem::take(&mut self.scratch.skipped_ind_card);
        for entry in self.prob.km.col_linear_entries(col_id) {
            if frame.is_expired() {
                break;
            }
            let r = entry.row_slot;
            let Some(before) = self.inc.linear_activity(r) else {
                continue;
            };
            let terms = self.prob.km.linear_terms(r);
            let after = before.saturating_add(i128::from(entry.coeff).saturating_mul(exact_shift));
            let range = self.inc.linear_range(r);
            let w = self.penalty.lin_weights.get(r).copied().unwrap_or(1);
            let before_cache = scoring::RowSavingCache::new(range, w, before);
            let after_cache = scoring::RowSavingCache::new(range, w, after);
            let both_invalid = !before_cache.is_valid() && !after_cache.is_valid();
            skipped_ind_card.clear();
            let mut chunk_work = 0_u64;
            for term in terms {
                let other = term.column.slot();
                chunk_work = chunk_work.saturating_add(2);
                if other != col && self.penalty.scores.is_movable(other) {
                    if has_ind_card
                        && self
                            .penalty
                            .scores
                            .touches_ind_or_card
                            .get(other)
                            .copied()
                            .unwrap_or(false)
                    {
                        skipped_ind_card.push(other);
                    } else if !both_invalid
                        && let Some(o_shift) =
                            self.penalty.scores.landings.get(other).copied().flatten()
                    {
                        let d = scoring::term_delta_sat(term.coeff, o_shift);
                        let ds = after_cache
                            .saving_for_delta(d)
                            .saturating_sub(before_cache.saving_for_delta(d));
                        if ds != 0 {
                            self.penalty.scores.add_score_known_landing(other, ds);
                        }
                    }
                }
                if chunk_work >= 1_024 {
                    frame.record(clock::CounterFamily::Polish, chunk_work);
                    chunk_work = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
            }
            if has_ind_card {
                for &other in &skipped_ind_card {
                    if frame.is_expired() {
                        break;
                    }
                    chunk_work = chunk_work.saturating_add(self.reland_col(other));
                    if chunk_work >= 1_024 {
                        frame.record(clock::CounterFamily::Polish, chunk_work);
                        chunk_work = 0;
                    }
                }
            }
            if chunk_work > 0 {
                frame.record(clock::CounterFamily::Polish, chunk_work);
            }
        }
        skipped_ind_card.clear();
        self.scratch.skipped_ind_card = skipped_ind_card;

        if let Some(ref mut cut) = self.penalty.cutoff {
            let oc = self.prob.obj_coeffs.get(col).copied().unwrap_or(0);
            if oc != 0 {
                let target = cut.target;
                let cut_w = cut.weight;
                let before_act = cut.act;
                let after_act = before_act.saturating_add(scoring::term_delta_sat(oc, exact_shift));
                cut.act = after_act;
                if !frame.is_expired() {
                    let viol_b_s = if before_act > target {
                        i128::try_from(before_act.abs_diff(target)).unwrap_or(i128::MAX / 4)
                    } else {
                        0
                    };
                    let viol_a_s = if after_act > target {
                        i128::try_from(after_act.abs_diff(target)).unwrap_or(i128::MAX / 4)
                    } else {
                        0
                    };
                    let i64_safe = before_act.unsigned_abs() < (1_u128 << 61)
                        && after_act.unsigned_abs() < (1_u128 << 61)
                        && target.unsigned_abs() < (1_u128 << 61);
                    let b_gap = if i64_safe {
                        (before_act - target) as i64
                    } else {
                        0
                    };
                    let a_gap = if i64_safe {
                        (after_act - target) as i64
                    } else {
                        0
                    };
                    let vb64 = b_gap.max(0);
                    let va64 = a_gap.max(0);
                    let obj_terms = self.prob.km.level_terms(self.prob.active_slot);
                    let mut skipped_cut = std::mem::take(&mut self.scratch.skipped_cut);
                    skipped_cut.clear();
                    let mut chunk_work = 0_u64;
                    for t in obj_terms {
                        let other = t.column.slot();
                        chunk_work = chunk_work.saturating_add(1);
                        if other != col && self.penalty.scores.is_movable(other) {
                            if has_ind_card
                                && self
                                    .penalty
                                    .scores
                                    .touches_ind_or_card
                                    .get(other)
                                    .copied()
                                    .unwrap_or(false)
                            {
                                skipped_cut.push(other);
                            } else if let Some(o_shift) =
                                self.penalty.scores.landings.get(other).copied().flatten()
                            {
                                if i64_safe
                                    && (o_shift == 1 || o_shift == -1)
                                    && t.coeff.unsigned_abs() < (1_u64 << 61)
                                {
                                    let d64 = if o_shift == 1 { t.coeff } else { -t.coeff };
                                    let diff_b = vb64 - b_gap.wrapping_add(d64).max(0);
                                    let diff_a = va64 - a_gap.wrapping_add(d64).max(0);
                                    if diff_a != diff_b {
                                        let s_b =
                                            scoring::mul_weight_i128(cut_w, i128::from(diff_b));
                                        let s_a =
                                            scoring::mul_weight_i128(cut_w, i128::from(diff_a));
                                        let ds = s_a.saturating_sub(s_b);
                                        if ds != 0 {
                                            self.penalty.scores.add_score_known_landing(other, ds);
                                        }
                                    }
                                } else {
                                    let d = scoring::term_delta_sat(t.coeff, o_shift);
                                    let moved_b = before_act.saturating_add(d);
                                    let moved_a = after_act.saturating_add(d);
                                    let mv_b_s = if moved_b > target {
                                        i128::try_from(moved_b.abs_diff(target))
                                            .unwrap_or(i128::MAX / 4)
                                    } else {
                                        0
                                    };
                                    let mv_a_s = if moved_a > target {
                                        i128::try_from(moved_a.abs_diff(target))
                                            .unwrap_or(i128::MAX / 4)
                                    } else {
                                        0
                                    };
                                    let diff_b = viol_b_s - mv_b_s;
                                    let diff_a = viol_a_s - mv_a_s;
                                    if diff_a != diff_b {
                                        let s_b = scoring::mul_weight_i128(cut_w, diff_b);
                                        let s_a = scoring::mul_weight_i128(cut_w, diff_a);
                                        let ds = s_a.saturating_sub(s_b);
                                        if ds != 0 {
                                            self.penalty.scores.add_score_known_landing(other, ds);
                                        }
                                    }
                                }
                            }
                        }
                        if chunk_work >= 1_024 {
                            frame.record(clock::CounterFamily::Polish, chunk_work);
                            chunk_work = 0;
                            if frame.is_expired() {
                                break;
                            }
                        }
                    }
                    if has_ind_card {
                        for &other in &skipped_cut {
                            if frame.is_expired() {
                                break;
                            }
                            chunk_work = chunk_work.saturating_add(self.reland_col(other));
                            if chunk_work >= 1_024 {
                                frame.record(clock::CounterFamily::Polish, chunk_work);
                                chunk_work = 0;
                            }
                        }
                    }
                    skipped_cut.clear();
                    self.scratch.skipped_cut = skipped_cut;
                    if chunk_work > 0 {
                        frame.record(clock::CounterFamily::Polish, chunk_work);
                    }
                }
            }
        }

        if let Some(slot_ref) = self.vals.get_mut(col) {
            *slot_ref = new_val;
        }
        self.inc
            .update_column(self.prob.km, col, cur_val, new_val, &self.vals, frame);

        self.reland_after_move(col, frame);
        true
    }

    pub(super) fn bump_violated_weights(&mut self, frame: &mut clock::ClockFrame<'_>) {
        let viol_lin_len = self.inc.violated_linear_rows().len();
        let mut hit_cap = false;

        let mut bump_ops = 0_u64;
        for &r in self.inc.violated_linear_rows() {
            bump_ops += 1;
            if bump_ops.is_multiple_of(64) {
                frame.record(clock::CounterFamily::Scan, 4);
                bump_ops = 0;
                if frame.is_expired() {
                    break;
                }
            }
            if let Some(w) = self.penalty.lin_weights.get_mut(r) {
                *w = w.saturating_add(1);
                if *w >= super::JUMP_WEIGHT_CAP {
                    hit_cap = true;
                }
            }
        }
        let rem_bump = bump_ops.div_ceil(16);
        if rem_bump > 0 {
            frame.record(clock::CounterFamily::Scan, rem_bump);
        }
        if let Some(ref mut cut) = self.penalty.cutoff
            && cut.is_violated()
        {
            cut.weight = cut.weight.saturating_add(1);
            if cut.weight >= super::JUMP_WEIGHT_CAP {
                hit_cap = true;
            }
        }

        if hit_cap {
            scoring::charge_dense_scan(frame, self.penalty.lin_weights.len());
            for w in &mut self.penalty.lin_weights {
                *w = (*w / 2).max(1);
            }
            if let Some(ref mut cut) = self.penalty.cutoff {
                cut.weight = (cut.weight / 2).max(1);
            }
            let mut work = 0_u64;
            for c in 0..self.prob.km.num_cols() {
                if frame.is_expired() {
                    break;
                }
                if self.penalty.scores.is_movable(c) {
                    work = work.saturating_add(self.reland_col(c));
                    if work >= 64 {
                        frame.record(clock::CounterFamily::Polish, work);
                        work = 0;
                    }
                }
            }
            if work > 0 {
                frame.record(clock::CounterFamily::Polish, work);
            }
            return;
        }

        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(viol_lin_len).unwrap_or(1).max(1),
        );
        for &r in self.inc.violated_linear_rows() {
            if frame.is_expired() {
                break;
            }
            let Some(act) = self.inc.linear_activity(r) else {
                continue;
            };
            let terms = self.prob.km.linear_terms(r);
            let range = self.inc.linear_range(r);
            let cache = scoring::RowSavingCache::new(range, 1, act);
            let mut chunk_work = 0_u64;
            for term in terms {
                let other = term.column.slot();
                chunk_work = chunk_work.saturating_add(1);
                if cache.is_valid()
                    && self.penalty.scores.is_movable(other)
                    && let Some(o_shift) =
                        self.penalty.scores.landings.get(other).copied().flatten()
                {
                    let ds = cache.saving_for_delta(scoring::term_delta_sat(term.coeff, o_shift));
                    if ds != 0 {
                        self.penalty.scores.add_score_known_landing(other, ds);
                    }
                }
                if chunk_work >= 1_024 {
                    frame.record(clock::CounterFamily::Polish, chunk_work);
                    chunk_work = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
            }
            if chunk_work > 0 {
                frame.record(clock::CounterFamily::Polish, chunk_work);
            }
        }
        if let Some(cut) = self.penalty.cutoff
            && cut.is_violated()
        {
            let obj_terms = self.prob.km.level_terms(self.prob.active_slot);
            let cache = scoring::RowSavingCache::new((None, Some(cut.target)), 1, cut.act);
            let mut chunk_work = 0_u64;
            for t in obj_terms {
                let other = t.column.slot();
                chunk_work = chunk_work.saturating_add(1);
                if cache.is_valid()
                    && self.penalty.scores.is_movable(other)
                    && let Some(o_shift) =
                        self.penalty.scores.landings.get(other).copied().flatten()
                {
                    let ds = cache.saving_for_delta(scoring::term_delta_sat(t.coeff, o_shift));
                    if ds != 0 {
                        self.penalty.scores.add_score_known_landing(other, ds);
                    }
                }
                if chunk_work >= 1_024 {
                    frame.record(clock::CounterFamily::Polish, chunk_work);
                    chunk_work = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
            }
            if chunk_work > 0 {
                frame.record(clock::CounterFamily::Polish, chunk_work);
            }
        }
    }

    pub(super) fn reland_after_move(&mut self, col: usize, frame: &mut clock::ClockFrame<'_>) {
        let mut work = 0_u64;
        if let Some(col_id) = self.prob.km.columns().get(col).map(|s| s.id)
            && (!self.prob.km.indicators().is_empty() || !self.prob.km.cardinalities().is_empty())
        {
            self.scratch.visited.reset();
            let mut ind_card_neighbors = std::mem::take(&mut self.scratch.ind_card_neighbors);
            ind_card_neighbors.clear();
            for &ind_slot in self.prob.km.literal_indicator_slots(col_id) {
                work = work.saturating_add(seed::gather_ind_neighbors(
                    self.prob.km,
                    ind_slot,
                    col,
                    &self.penalty.scores,
                    &mut self.scratch.visited,
                    &mut ind_card_neighbors,
                ));
            }
            for entry in self.prob.km.col_indicator_payload_entries(col_id) {
                work = work.saturating_add(seed::gather_ind_neighbors(
                    self.prob.km,
                    entry.row_slot,
                    col,
                    &self.penalty.scores,
                    &mut self.scratch.visited,
                    &mut ind_card_neighbors,
                ));
            }
            for &card_slot in self.prob.km.col_cardinality_slots(col_id) {
                for cid in self.prob.km.cardinality_columns(card_slot) {
                    work = work.saturating_add(1);
                    let other = cid.slot();
                    if other != col
                        && self.penalty.scores.is_movable(other)
                        && self.scratch.visited.insert(other)
                    {
                        ind_card_neighbors.push(other);
                    }
                }
            }
            for &n_col in &ind_card_neighbors {
                if frame.is_expired() {
                    break;
                }
                work = work.saturating_add(self.reland_col(n_col));
                if work >= 1_024 {
                    frame.record(clock::CounterFamily::Polish, work);
                    work = 0;
                }
            }
            ind_card_neighbors.clear();
            self.scratch.ind_card_neighbors = ind_card_neighbors;
        }
        let final_work = work.saturating_add(self.reland_col(col));
        frame.record(clock::CounterFamily::Polish, final_work.max(1));
    }

    /// Recomputes [`super::rows::HubCover`] in `O(violated row terms + guard in-edges)`, priced like the
    /// walk's other list scans (one Polish operation per 16 entries).
    pub(super) fn refresh_hub_cover(&mut self, frame: &mut clock::ClockFrame<'_>) {
        let cover = &mut self.scratch.hub_cover;
        let reverse = self.prob.guard.reverse.as_slice();
        let is_hub = self.prob.guard.is_hub.as_slice();
        let mut ops = u64::try_from(cover.touched.len()).unwrap_or(u64::MAX);
        for &p in &cover.touched {
            if let (Some(w), Some(l)) = (cover.weight.get_mut(p), cover.last_row.get_mut(p)) {
                *w = 0;
                *l = 0;
            }
        }
        cover.touched.clear();
        for &r in self.inc.violated_linear_rows() {
            if frame.is_expired() {
                break;
            }
            let terms = self.prob.km.linear_terms(r);
            ops = ops.saturating_add(1);
            if terms.len() <= 2 {
                continue;
            }
            let w = self.penalty.lin_weights.get(r).copied().unwrap_or(1);
            let mark = r.saturating_add(1);
            for term in terms {
                let ins = reverse
                    .get(term.column.slot())
                    .map_or(&[][..], Vec::as_slice);
                ops = ops.saturating_add(u64::try_from(ins.len()).unwrap_or(0).saturating_add(1));
                for &p in ins {
                    if !is_hub.get(p).copied().unwrap_or(false) {
                        continue;
                    }
                    if let (Some(cw), Some(cl)) =
                        (cover.weight.get_mut(p), cover.last_row.get_mut(p))
                        && *cl != mark
                    {
                        if *cl == 0 {
                            cover.touched.push(p);
                        }
                        *cl = mark;
                        *cw = cw.saturating_add(w);
                    }
                }
            }
            if ops >= 1_024 {
                frame.record(clock::CounterFamily::Polish, ops / 16);
                ops %= 16;
            }
        }
        frame.record(clock::CounterFamily::Polish, ops.div_ceil(16).max(1));
    }
}
