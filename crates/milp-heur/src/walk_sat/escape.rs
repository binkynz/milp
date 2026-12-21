//! Plateau escape strategies: implied-guard pairs, broken-row moves, and pool sampling.

use milp_core::clock;

use super::guard;
use super::rows;
use super::scoring;
use crate::verify;

impl<'a> super::WalkSatState<'a> {
    pub(super) fn try_implied_guard_escape(
        &mut self,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let lin_len = self.inc.violated_linear_rows().len();
        let ind_len = self.inc.violated_indicator_rows().len();
        let card_len = self.inc.violated_cardinality_rows().len();
        let total = lin_len.saturating_add(ind_len).saturating_add(card_len);
        if total == 0 || frame.is_expired() {
            return false;
        }

        let scaled_wu = u64::try_from(total)
            .unwrap_or(u64::MAX)
            .saturating_mul(16)
            .max(2_048);
        let base_cap = clock::DetClock::work_units_to_sub_ticks(scaled_wu);
        let gather_cap = frame
            .budget_remaining_sub_ticks()
            .map_or(base_cap, |rem| (rem / 4).max(base_cap.min(rem / 2)))
            .max(1);
        let mut escape_frame = frame.push_frame_sub_ticks(gather_cap);
        self.scratch.visited.reset();
        let mut row_cols: Vec<usize> = Vec::new();
        let mut sampled_lin: Option<usize> = None;
        let mut scan_ops = 0_u64;
        let record_scan = |ops: &mut u64, esc: &mut clock::ClockFrame<'_>| -> bool {
            *ops = ops.saturating_add(1);
            if *ops >= 64 {
                esc.record(clock::CounterFamily::Polish, *ops);
                *ops = 0;
            }
            esc.is_expired()
        };

        if lin_len > 0 {
            let mut max_w = 0_u64;
            let mut max_r: Option<usize> = None;
            let mut tie_count = 0_u64;
            for &r in self.inc.violated_linear_rows() {
                if record_scan(&mut scan_ops, &mut escape_frame) {
                    break;
                }
                let w = self.penalty.lin_weights.get(r).copied().unwrap_or(1);
                if w > max_w {
                    max_w = w;
                    max_r = Some(r);
                    tie_count = 1;
                } else if w == max_w {
                    tie_count = tie_count.saturating_add(1);
                    if rng.next_bounded(tie_count) == 0 {
                        max_r = Some(r);
                    }
                }
            }
            if let Some(r) = max_r {
                sampled_lin = Some(r);
                for term in self.prob.km.linear_terms(r) {
                    if record_scan(&mut scan_ops, &mut escape_frame) {
                        break;
                    }
                    let c = term.column.slot();
                    if self.penalty.scores.is_movable(c)
                        && !self.prob.guard.edges.get(c).is_none_or(Vec::is_empty)
                        && self.scratch.visited.insert(c)
                    {
                        row_cols.push(c);
                    }
                }
            }
        }
        let sample_start = usize::try_from(rng.next_u64() % (total as u64)).unwrap_or(0);
        for off in 0..total {
            if escape_frame.is_expired() {
                break;
            }
            let draw = (sample_start + off) % total;
            if draw < lin_len {
                if let Some(&r) = self.inc.violated_linear_rows().get(draw)
                    && sampled_lin != Some(r)
                {
                    for term in self.prob.km.linear_terms(r) {
                        if record_scan(&mut scan_ops, &mut escape_frame) {
                            break;
                        }
                        let c = term.column.slot();
                        if self.penalty.scores.is_movable(c)
                            && !self.prob.guard.edges.get(c).is_none_or(Vec::is_empty)
                            && self.scratch.visited.insert(c)
                        {
                            row_cols.push(c);
                        }
                    }
                }
            } else if draw < lin_len + ind_len {
                if let Some(&ind_slot) = self.inc.violated_indicator_rows().get(draw - lin_len)
                    && let Some(ind) = self.prob.km.indicators().get(ind_slot)
                {
                    let _ = record_scan(&mut scan_ops, &mut escape_frame);
                    let lc = ind.literal.slot();
                    if self.penalty.scores.is_movable(lc)
                        && !self.prob.guard.edges.get(lc).is_none_or(Vec::is_empty)
                        && self.scratch.visited.insert(lc)
                    {
                        row_cols.push(lc);
                    }
                    for term in self.prob.km.indicator_terms(ind_slot) {
                        if record_scan(&mut scan_ops, &mut escape_frame) {
                            break;
                        }
                        let c = term.column.slot();
                        if self.penalty.scores.is_movable(c)
                            && !self.prob.guard.edges.get(c).is_none_or(Vec::is_empty)
                            && self.scratch.visited.insert(c)
                        {
                            row_cols.push(c);
                        }
                    }
                }
            } else if let Some(&card_slot) = self
                .inc
                .violated_cardinality_rows()
                .get(draw - lin_len - ind_len)
            {
                for cid in self.prob.km.cardinality_columns(card_slot) {
                    if record_scan(&mut scan_ops, &mut escape_frame) {
                        break;
                    }
                    let c = cid.slot();
                    if self.penalty.scores.is_movable(c)
                        && !self.prob.guard.edges.get(c).is_none_or(Vec::is_empty)
                        && self.scratch.visited.insert(c)
                    {
                        row_cols.push(c);
                    }
                }
            }
        }
        if scan_ops > 0 {
            escape_frame.record(clock::CounterFamily::Polish, scan_ops);
        }
        if row_cols.is_empty() || escape_frame.is_expired() {
            let _ = escape_frame.finish();
            return false;
        }
        self.refresh_hub_cover(&mut escape_frame);
        let mut best_cov_for_col: Vec<(usize, u64, u64, u64)> = Vec::with_capacity(row_cols.len());
        for c in row_cols {
            if escape_frame.is_expired() {
                break;
            }
            let mut best_cov = 0_u64;
            if let Some(edges) = self.prob.guard.edges.get(c) {
                escape_frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(edges.len().div_ceil(16).max(1)).unwrap_or(1),
                );
                for edge in edges {
                    let cov = self.scratch.hub_cover.get(edge.partner);
                    if cov > best_cov {
                        best_cov = cov;
                    }
                }
            }
            let prio = self.prob.guard.prio.get(c).copied().unwrap_or(0);
            let tie = rng.next_u64();
            best_cov_for_col.push((c, best_cov, prio, tie));
        }
        best_cov_for_col.sort_unstable_by(|&(ca, cov_a, pa, ta), &(cb, cov_b, pb, tb)| {
            cov_b
                .cmp(&cov_a)
                .then_with(|| pb.cmp(&pa))
                .then_with(|| ta.cmp(&tb))
                .then_with(|| ca.cmp(&cb))
        });

        let mut best: Option<(i128, u64, u64, usize, i64, usize, i64)> = None;

        for &(c_a, _, _, _) in &best_cov_for_col {
            if escape_frame.is_expired() {
                break;
            }
            // First improvement: the best pair of the first column (in cover order) that has
            // one is taken, so a call costs what it takes to find an improving pair.
            if best.is_some() {
                break;
            }
            let Some(cbox_a) = self.prob.boxes.get(c_a) else {
                continue;
            };
            let (lo_a, hi_a) = verify::box_bounds_i64(cbox_a);
            let old_a = self.vals.get(c_a).copied().unwrap_or(0);
            let cand_a_vals: [Option<i64>; 2] = if hi_a.saturating_sub(lo_a) == 1 {
                [Some(if old_a == lo_a { hi_a } else { lo_a }), None]
            } else {
                [
                    (old_a < hi_a).then_some(old_a.saturating_add(1)),
                    (old_a > lo_a).then_some(old_a.saturating_sub(1)),
                ]
            };
            let edges_len = self.prob.guard.edges.get(c_a).map_or(0, Vec::len);

            // `c_a` moves once per candidate value; each partner is scored on the moved state.
            for new_a in cand_a_vals.into_iter().flatten() {
                let mut dv_a: Option<i128> = None;
                for e_idx in 0..edges_len {
                    if escape_frame.is_expired() {
                        break;
                    }
                    escape_frame.record(clock::CounterFamily::Polish, 1);
                    let Some(edge) = self
                        .prob
                        .guard
                        .edges
                        .get(c_a)
                        .and_then(|v| v.get(e_idx))
                        .copied()
                    else {
                        break;
                    };
                    let c_b = edge.partner;
                    if c_b == c_a || !self.penalty.scores.is_movable(c_b) {
                        continue;
                    }
                    let Some(cbox_b) = self.prob.boxes.get(c_b) else {
                        continue;
                    };
                    let (lo_b, hi_b) = verify::box_bounds_i64(cbox_b);
                    let old_b = self.vals.get(c_b).copied().unwrap_or(0);
                    let Some(new_b) =
                        guard::implied_partner_target(edge, (c_a, new_a), (old_b, lo_b, hi_b))
                    else {
                        continue;
                    };
                    if new_b == old_b {
                        continue;
                    }
                    let dv_a = match dv_a {
                        Some(d) => d,
                        None => {
                            escape_frame.record(
                                clock::CounterFamily::Polish,
                                scoring::column_touches(self.prob.km, c_a),
                            );
                            let d = self.inc.delta_weighted_violation(
                                self.prob.km,
                                c_a,
                                old_a,
                                new_a,
                                &self.penalty.lin_weights,
                            );
                            if let Some(sa) = self.vals.get_mut(c_a) {
                                *sa = new_a;
                            }
                            self.inc.update_column(
                                self.prob.km,
                                c_a,
                                old_a,
                                new_a,
                                &self.vals,
                                &mut escape_frame,
                            );
                            dv_a = Some(d);
                            d
                        }
                    };
                    escape_frame.record(
                        clock::CounterFamily::Polish,
                        scoring::column_touches(self.prob.km, c_b),
                    );
                    let dv_b = self.inc.delta_weighted_violation(
                        self.prob.km,
                        c_b,
                        old_b,
                        new_b,
                        &self.penalty.lin_weights,
                    );
                    let mut saving = -(dv_a.saturating_add(dv_b));
                    if let Some(cut) = self.penalty.cutoff {
                        let oc_a = self.prob.obj_coeffs.get(c_a).copied().unwrap_or(0);
                        let oc_b = self.prob.obj_coeffs.get(c_b).copied().unwrap_or(0);
                        let shift_a = i128::from(new_a) - i128::from(old_a);
                        let shift_b = i128::from(new_b) - i128::from(old_b);
                        let cut_after = cut
                            .act
                            .saturating_add(i128::from(oc_a).saturating_mul(shift_a))
                            .saturating_add(i128::from(oc_b).saturating_mul(shift_b));
                        let w = i128::from(cut.weight);
                        let now_v = i128::try_from(cut.violation_at(cut.act)).unwrap_or(0);
                        let aft_v = i128::try_from(cut.violation_at(cut_after)).unwrap_or(0);
                        saving =
                            saving.saturating_add(w.saturating_mul(now_v.saturating_sub(aft_v)));
                    }

                    if saving > 0 {
                        escape_frame.record(clock::CounterFamily::Polish, 1);
                        let b_cov = self.scratch.hub_cover.get(c_b);
                        let prio = self
                            .prob
                            .guard
                            .prio
                            .get(c_a)
                            .copied()
                            .unwrap_or(0)
                            .saturating_add(self.prob.guard.prio.get(c_b).copied().unwrap_or(0));
                        let better = best.is_none_or(|(bs, bc_cov, bp, ba, _, bb, _)| {
                            saving > bs
                                || (saving == bs
                                    && (b_cov > bc_cov
                                        || (b_cov == bc_cov
                                            && (prio > bp
                                                || (prio == bp && (c_a, c_b) < (ba, bb))))))
                        });
                        if better {
                            best = Some((saving, b_cov, prio, c_a, new_a, c_b, new_b));
                        }
                    }
                }
                if dv_a.is_some() {
                    if let Some(sa) = self.vals.get_mut(c_a) {
                        *sa = old_a;
                    }
                    self.inc.update_column(
                        self.prob.km,
                        c_a,
                        new_a,
                        old_a,
                        &self.vals,
                        &mut escape_frame,
                    );
                }
            }
        }
        let _ = escape_frame.finish();

        let Some((_, _, _, c_a, new_a, c_b, new_b)) = best else {
            frame.record(clock::CounterFamily::Polish, 1);
            return false;
        };
        // Both halves keep every neighbour's jump score current, like a single jump.
        let old_a = self.vals.get(c_a).copied().unwrap_or(0);
        let moved_a = self.apply_value_move(c_a, old_a, new_a, frame);
        let old_b = self.vals.get(c_b).copied().unwrap_or(0);
        let moved_b = self.apply_value_move(c_b, old_b, new_b, frame);

        moved_a || moved_b
    }

    pub(super) fn escape_broken_row(
        &mut self,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let lin_len = self.inc.violated_linear_rows().len();
        let ind_len = self.inc.violated_indicator_rows().len();
        let card_len = self.inc.violated_cardinality_rows().len();
        let cut_broken = usize::from(
            self.penalty
                .cutoff
                .is_some_and(rows::CutoffRow::is_violated),
        );
        let total = lin_len
            .saturating_add(ind_len)
            .saturating_add(card_len)
            .saturating_add(cut_broken);
        if total == 0 {
            return false;
        }

        let draw = usize::try_from(rng.next_u64() % (total as u64)).unwrap_or(0);
        self.scratch.visited.reset();
        let mut row_cols: Vec<usize> = Vec::new();
        let mut scan_ops = 0_u64;

        if draw < lin_len {
            if let Some(&r) = self.inc.violated_linear_rows().get(draw) {
                for term in self.prob.km.linear_terms(r) {
                    scan_ops = scan_ops.saturating_add(1);
                    let c = term.column.slot();
                    if self.penalty.scores.is_movable(c) && self.scratch.visited.insert(c) {
                        row_cols.push(c);
                    }
                    if scan_ops.is_multiple_of(1_024) {
                        frame.record(clock::CounterFamily::Scan, 128);
                        if frame.is_expired() {
                            break;
                        }
                    }
                }
            }
        } else if draw < lin_len + ind_len {
            if let Some(&ind_slot) = self.inc.violated_indicator_rows().get(draw - lin_len)
                && let Some(ind) = self.prob.km.indicators().get(ind_slot)
            {
                scan_ops = scan_ops.saturating_add(1);
                let lc = ind.literal.slot();
                if self.penalty.scores.is_movable(lc) && self.scratch.visited.insert(lc) {
                    row_cols.push(lc);
                }
                for term in self.prob.km.indicator_terms(ind_slot) {
                    scan_ops = scan_ops.saturating_add(1);
                    let c = term.column.slot();
                    if self.penalty.scores.is_movable(c) && self.scratch.visited.insert(c) {
                        row_cols.push(c);
                    }
                    if scan_ops >= 64 {
                        frame.record(clock::CounterFamily::Scan, 4);
                        scan_ops = 0;
                        if frame.is_expired() {
                            break;
                        }
                    }
                }
            }
        } else if draw < lin_len + ind_len + card_len {
            if let Some(&card_slot) = self
                .inc
                .violated_cardinality_rows()
                .get(draw - lin_len - ind_len)
            {
                for cid in self.prob.km.cardinality_columns(card_slot) {
                    scan_ops = scan_ops.saturating_add(1);
                    let c = cid.slot();
                    if self.penalty.scores.is_movable(c) && self.scratch.visited.insert(c) {
                        row_cols.push(c);
                    }
                    if scan_ops >= 64 {
                        frame.record(clock::CounterFamily::Scan, 4);
                        scan_ops = 0;
                        if frame.is_expired() {
                            break;
                        }
                    }
                }
            }
        } else {
            for t in self.prob.km.level_terms(self.prob.active_slot) {
                scan_ops = scan_ops.saturating_add(1);
                let c = t.column.slot();
                if self.penalty.scores.is_movable(c) && self.scratch.visited.insert(c) {
                    row_cols.push(c);
                }
                if scan_ops >= 64 {
                    frame.record(clock::CounterFamily::Scan, 4);
                    scan_ops = 0;
                    if frame.is_expired() {
                        break;
                    }
                }
            }
        }

        if scan_ops > 0 {
            frame.record(clock::CounterFamily::Polish, scan_ops.div_ceil(16).max(1));
        }
        if row_cols.is_empty() || frame.is_expired() {
            return false;
        }

        let mut best: Option<(i128, usize)> = None;
        let mut rel_work = 0_u64;
        for c in row_cols {
            if frame.is_expired() {
                break;
            }
            rel_work = rel_work.saturating_add(self.reland_col(c));
            if rel_work >= 64 {
                frame.record(clock::CounterFamily::Polish, rel_work);
                rel_work = 0;
            }
            if self
                .penalty
                .scores
                .landings
                .get(c)
                .copied()
                .flatten()
                .is_some()
            {
                let s = self.penalty.scores.scores.get(c).copied().unwrap_or(0);
                if best.is_none_or(|(bs, bc)| s > bs || (s == bs && c < bc)) {
                    best = Some((s, c));
                }
            }
        }
        if rel_work > 0 {
            frame.record(clock::CounterFamily::Polish, rel_work);
        }

        match best {
            Some((_, chosen)) => self.apply_jump_move(chosen, frame),
            None => false,
        }
    }

    /// Best of up to [`super::JUMP_SAMPLE_SIZE`] uniform draws from the positive-score pool (all of
    /// it when smaller), ties to the lower column index, as in feasibility jump.
    pub(super) fn sample_good_column(&self, rng: &mut clock::DeterministicRng) -> Option<usize> {
        let pool = &self.penalty.scores.good_cols;
        let mut best: Option<(i128, usize)> = None;
        let mut consider = |c: usize| {
            let s = self.penalty.scores.scores.get(c).copied().unwrap_or(0);
            if best.is_none_or(|(bs, bc)| s > bs || (s == bs && c < bc)) {
                best = Some((s, c));
            }
        };
        if pool.len() <= super::JUMP_SAMPLE_SIZE {
            pool.iter().copied().for_each(&mut consider);
        } else {
            let len = u64::try_from(pool.len()).unwrap_or(u64::MAX);
            for _ in 0..super::JUMP_SAMPLE_SIZE {
                let pick = usize::try_from(rng.next_bounded(len)).unwrap_or(0);
                if let Some(&c) = pool.get(pick) {
                    consider(c);
                }
            }
        }

        best.map(|(_, c)| c)
    }
}
