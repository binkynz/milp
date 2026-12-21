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
            skipped_ind_card.clear();
            let mut chunk_work = 0_u64;
            for term in terms {
                let other = term.column.slot();
                chunk_work = chunk_work.saturating_add(2);
                if other != col && self.penalty.scores.is_movable(other) {
                    if self
                        .penalty
                        .scores
                        .touches_ind_or_card
                        .get(other)
                        .copied()
                        .unwrap_or(false)
                    {
                        skipped_ind_card.push(other);
                    } else if let Some(o_shift) =
                        self.penalty.scores.landings.get(other).copied().flatten()
                    {
                        let s_after =
                            scoring::linear_row_saving(range, w, after, term.coeff, o_shift);
                        let s_before =
                            scoring::linear_row_saving(range, w, before, term.coeff, o_shift);
                        self.penalty
                            .scores
                            .add_score(other, s_after.saturating_sub(s_before));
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
            if chunk_work > 0 {
                frame.record(clock::CounterFamily::Polish, chunk_work);
            }
        }
        skipped_ind_card.clear();
        self.scratch.skipped_ind_card = skipped_ind_card;

        if let Some(ref mut cut) = self.penalty.cutoff {
            let oc = self.prob.obj_coeffs.get(col).copied().unwrap_or(0);
            if oc != 0 {
                let before_cut = *cut;
                let after_act = cut
                    .act
                    .saturating_add(i128::from(oc).saturating_mul(exact_shift));
                cut.act = after_act;
                let mut after_cut = before_cut;
                after_cut.act = after_act;
                let obj_terms = self.prob.km.level_terms(self.prob.active_slot);
                let mut skipped_cut = std::mem::take(&mut self.scratch.skipped_cut);
                skipped_cut.clear();
                let mut chunk_work = 0_u64;
                for t in obj_terms {
                    if frame.is_expired() {
                        break;
                    }
                    let other = t.column.slot();
                    chunk_work = chunk_work.saturating_add(1);
                    if other != col && self.penalty.scores.is_movable(other) {
                        if self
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
                            let w = i128::from(before_cut.weight);
                            let viol_b = before_cut.violation_at(before_cut.act);
                            let viol_a = after_cut.violation_at(after_act);
                            let moved_b = before_cut
                                .act
                                .saturating_add(i128::from(t.coeff).saturating_mul(o_shift));
                            let moved_a = after_act
                                .saturating_add(i128::from(t.coeff).saturating_mul(o_shift));
                            let s_b = w.saturating_mul(
                                i128::try_from(viol_b).unwrap_or(i128::MAX / 4)
                                    - i128::try_from(before_cut.violation_at(moved_b))
                                        .unwrap_or(i128::MAX / 4),
                            );
                            let s_a = w.saturating_mul(
                                i128::try_from(viol_a).unwrap_or(i128::MAX / 4)
                                    - i128::try_from(after_cut.violation_at(moved_a))
                                        .unwrap_or(i128::MAX / 4),
                            );
                            self.penalty
                                .scores
                                .add_score(other, s_a.saturating_sub(s_b));
                        }
                    }
                    if chunk_work >= 1_024 {
                        frame.record(clock::CounterFamily::Polish, chunk_work);
                        chunk_work = 0;
                    }
                }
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
                skipped_cut.clear();
                self.scratch.skipped_cut = skipped_cut;
                if chunk_work > 0 {
                    frame.record(clock::CounterFamily::Polish, chunk_work);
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
        for idx in 0..viol_lin_len {
            bump_ops += 1;
            if bump_ops.is_multiple_of(64) {
                frame.record(clock::CounterFamily::Scan, 4);
                bump_ops = 0;
                if frame.is_expired() {
                    break;
                }
            }
            let Some(&r) = self.inc.violated_linear_rows().get(idx) else {
                continue;
            };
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
        for idx in 0..viol_lin_len {
            if frame.is_expired() {
                break;
            }
            let Some(&r) = self.inc.violated_linear_rows().get(idx) else {
                continue;
            };
            let Some(act) = self.inc.linear_activity(r) else {
                continue;
            };
            let terms = self.prob.km.linear_terms(r);
            let range = self.inc.linear_range(r);
            let mut chunk_work = 0_u64;
            for term in terms {
                let other = term.column.slot();
                chunk_work = chunk_work.saturating_add(1);
                if self.penalty.scores.is_movable(other)
                    && let Some(o_shift) =
                        self.penalty.scores.landings.get(other).copied().flatten()
                {
                    let ds = scoring::linear_row_saving(range, 1, act, term.coeff, o_shift);
                    self.penalty.scores.add_score(other, ds);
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
            let mut chunk_work = 0_u64;
            for t in obj_terms {
                let other = t.column.slot();
                chunk_work = chunk_work.saturating_add(1);
                if self.penalty.scores.is_movable(other)
                    && let Some(o_shift) =
                        self.penalty.scores.landings.get(other).copied().flatten()
                {
                    let ds = scoring::linear_row_saving(
                        (None, Some(cut.target)),
                        1,
                        cut.act,
                        t.coeff,
                        o_shift,
                    );
                    self.penalty.scores.add_score(other, ds);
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
            let mut ind_card_neighbors = Vec::new();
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
            for n_col in ind_card_neighbors {
                if frame.is_expired() {
                    break;
                }
                work = work.saturating_add(self.reland_col(n_col));
                if work >= 1_024 {
                    frame.record(clock::CounterFamily::Polish, work);
                    work = 0;
                }
            }
        }
        let final_work = work.saturating_add(self.reland_col(col));
        frame.record(clock::CounterFamily::Polish, final_work.max(1));
    }

    /// Recomputes [`super::rows::HubCover`] in `O(violated row terms + guard in-edges)`, priced like the
    /// walk's other list scans (one Polish operation per 16 entries).
    pub(super) fn refresh_hub_cover(&mut self, frame: &mut clock::ClockFrame<'_>) {
        let cover = &mut self.scratch.hub_cover;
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
                let ins = self
                    .prob
                    .guard
                    .reverse
                    .get(term.column.slot())
                    .map_or(&[][..], Vec::as_slice);
                ops = ops.saturating_add(u64::try_from(ins.len()).unwrap_or(0).saturating_add(1));
                for &p in ins {
                    if !self.prob.guard.is_hub.get(p).copied().unwrap_or(false) {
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
