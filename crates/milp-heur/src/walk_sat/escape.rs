//! Plateau escape strategies: implied-guard pairs, broken-row moves, and pool sampling.

use milp_core::{clock, util};

use super::guard;
use super::rows;
use super::scoring;
use crate::verify;

/// One value change of one column.
#[derive(Clone, Copy)]
struct Step {
    col: usize,
    old: i64,
    new: i64,
}

/// A pair of implied moves, ranked by violation saving, then by how much violated weight the
/// partner hub covers, then by structural priority, then by the lower columns.
#[derive(Clone, Copy)]
struct GuardPair {
    saving: i128,
    cover: u64,
    prio: u64,
    first: Step,
    second: Step,
}

impl GuardPair {
    fn beats(&self, other: &Self) -> bool {
        let rank = |p: &Self| (p.saving, p.cover, p.prio);
        let cols = |p: &Self| (p.first.col, p.second.col);

        rank(self) > rank(other) || (rank(self) == rank(other) && cols(self) < cols(other))
    }
}

/// Polish operations of an escape search, charged 64 at a time.
#[derive(Default)]
struct EscapeScan {
    ops: u64,
}

impl EscapeScan {
    /// Counts one operation; returns `true` once the frame is spent.
    fn tick(&mut self, frame: &mut clock::ClockFrame<'_>) -> bool {
        self.ops = self.ops.saturating_add(1);
        if self.ops >= 64 {
            self.flush(frame);
        }

        frame.is_expired()
    }

    fn flush(&mut self, frame: &mut clock::ClockFrame<'_>) {
        if self.ops > 0 {
            frame.record(clock::CounterFamily::Polish, self.ops);
            self.ops = 0;
        }
    }
}

impl<'a> super::WalkSatState<'a> {
    pub(super) fn try_implied_guard_escape(
        &mut self,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let total = self
            .inc
            .violated_linear_rows()
            .len()
            .saturating_add(self.inc.violated_indicator_rows().len())
            .saturating_add(self.inc.violated_cardinality_rows().len());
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
        let row_cols = self.guarded_columns(total, rng, &mut escape_frame);
        if row_cols.is_empty() || escape_frame.is_expired() {
            return false;
        }
        let order = self.rank_by_cover(row_cols, rng, &mut escape_frame);
        let mut best: Option<GuardPair> = None;
        for col in order {
            // First improvement: the best pair of the first column (in cover order) that has
            // one is taken, so a call costs what it takes to find an improving pair.
            if escape_frame.is_expired() || best.is_some() {
                break;
            }
            self.find_guard_pair(col, &mut best, &mut escape_frame);
        }
        let _ = escape_frame.finish();

        let Some(GuardPair { first, second, .. }) = best else {
            frame.record(clock::CounterFamily::Polish, 1);
            return false;
        };
        // Both halves keep every neighbour's jump score current, like a single jump.
        let old_a = self.vals.get(first.col).copied().unwrap_or(0);
        let moved_a = self.apply_value_move(first.col, old_a, first.new, frame);
        let old_b = self.vals.get(second.col).copied().unwrap_or(0);
        let moved_b = self.apply_value_move(second.col, old_b, second.new, frame);

        moved_a || moved_b
    }

    /// Movable columns with guard edges in the violated rows: the heaviest linear row first, then
    /// all `total` violated rows from a random one on.
    fn guarded_columns(
        &mut self,
        total: usize,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Vec<usize> {
        let km = self.prob.km;
        self.scratch.visited.reset();
        let mut out: Vec<usize> = Vec::new();
        let mut scan = EscapeScan::default();
        let heaviest = self.heaviest_violated_row(rng, &mut scan, frame);
        if let Some(r) = heaviest {
            let cols = km.linear_terms(r).iter().map(|t| t.column.slot());
            self.gather_guarded(cols, &mut out, &mut scan, frame);
        }

        let lin_len = self.inc.violated_linear_rows().len();
        let ind_len = self.inc.violated_indicator_rows().len();
        let sample_start = usize::try_from(rng.next_u64() % (total as u64)).unwrap_or(0);
        for off in 0..total {
            if frame.is_expired() {
                break;
            }
            let draw = (sample_start + off) % total;
            if draw < lin_len {
                let row = self.inc.violated_linear_rows().get(draw).copied();
                if let Some(r) = row.filter(|_| row != heaviest) {
                    let cols = km.linear_terms(r).iter().map(|t| t.column.slot());
                    self.gather_guarded(cols, &mut out, &mut scan, frame);
                }
            } else if draw < lin_len + ind_len {
                let slot = self.inc.violated_indicator_rows().get(draw - lin_len);
                if let Some(&ind_slot) = slot
                    && let Some(ind) = km.indicators().get(ind_slot)
                {
                    let _ = scan.tick(frame);
                    self.visit_guarded(ind.literal.slot(), &mut out);
                    let terms = km.indicator_terms(ind_slot);
                    let cols = terms.iter().map(|t| t.column.slot());
                    self.gather_guarded(cols, &mut out, &mut scan, frame);
                }
            } else {
                let slot = draw - lin_len - ind_len;
                if let Some(&card_slot) = self.inc.violated_cardinality_rows().get(slot) {
                    let cols = km.cardinality_columns(card_slot).iter().map(|c| c.slot());
                    self.gather_guarded(cols, &mut out, &mut scan, frame);
                }
            }
        }
        scan.flush(frame);

        out
    }

    /// Violated linear row of the largest breakout weight, ties broken uniformly.
    fn heaviest_violated_row(
        &self,
        rng: &mut clock::DeterministicRng,
        scan: &mut EscapeScan,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<usize> {
        let mut max_w = 0_u64;
        let mut max_r: Option<usize> = None;
        let mut tie_count = 0_u64;
        for &r in self.inc.violated_linear_rows() {
            if scan.tick(frame) {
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

        max_r
    }

    fn gather_guarded(
        &mut self,
        cols: impl Iterator<Item = usize>,
        out: &mut Vec<usize>,
        scan: &mut EscapeScan,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        for col in cols {
            if scan.tick(frame) {
                break;
            }
            self.visit_guarded(col, out);
        }
    }

    fn visit_guarded(&mut self, col: usize, out: &mut Vec<usize>) {
        if self.penalty.scores.is_movable(col)
            && !self.prob.guard.edges.get(col).is_none_or(Vec::is_empty)
            && self.scratch.visited.insert(col)
        {
            out.push(col);
        }
    }

    /// Orders `cols` by the best cover among their guard partners, then by structural priority,
    /// then at random.
    fn rank_by_cover(
        &mut self,
        cols: Vec<usize>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> impl Iterator<Item = usize> + use<> {
        self.refresh_hub_cover(frame);
        let mut ranked: Vec<(usize, u64, u64, u64)> = Vec::with_capacity(cols.len());
        for c in cols {
            if frame.is_expired() {
                break;
            }
            let mut best_cov = 0_u64;
            if let Some(edges) = self.prob.guard.edges.get(c) {
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(edges.len().div_ceil(16).max(1)).unwrap_or(1),
                );
                for edge in edges {
                    best_cov = best_cov.max(self.scratch.hub_cover.get(edge.partner));
                }
            }
            ranked.push((c, best_cov, self.structural_prio(c), rng.next_u64()));
        }
        ranked.sort_unstable_by(|&(ca, cov_a, pa, ta), &(cb, cov_b, pb, tb)| {
            cov_b
                .cmp(&cov_a)
                .then_with(|| pb.cmp(&pa))
                .then_with(|| ta.cmp(&tb))
                .then_with(|| ca.cmp(&cb))
        });

        ranked.into_iter().map(|(c, ..)| c)
    }

    fn structural_prio(&self, col: usize) -> u64 {
        self.prob.guard.prio.get(col).copied().unwrap_or(0)
    }

    /// Scores the implied partner moves of each neighbor value of `col` into `best`.
    fn find_guard_pair(
        &mut self,
        col: usize,
        best: &mut Option<GuardPair>,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        let Some(cbox) = self.prob.boxes.get(col) else {
            return;
        };
        let (lo, hi) = verify::box_bounds_i64(cbox);
        let old = self.vals.get(col).copied().unwrap_or(0);
        let targets: [Option<i64>; 2] = if hi.saturating_sub(lo) == 1 {
            [Some(if old == lo { hi } else { lo }), None]
        } else {
            [
                (old < hi).then_some(old.saturating_add(1)),
                (old > lo).then_some(old.saturating_sub(1)),
            ]
        };
        for new in targets.into_iter().flatten() {
            self.score_partners(Step { col, old, new }, best, frame);
        }
    }

    /// Scores every implied partner of `first`, which moves once: partners are scored on the moved
    /// state, and `first` moves back at the end.
    fn score_partners(
        &mut self,
        first: Step,
        best: &mut Option<GuardPair>,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        let edges = self
            .prob
            .guard
            .edges
            .get(first.col)
            .map_or(&[][..], Vec::as_slice);
        let mut dv_first: Option<i128> = None;
        for &edge in edges {
            if frame.is_expired() {
                break;
            }
            frame.record(clock::CounterFamily::Polish, 1);
            let partner = edge.partner;
            if partner == first.col || !self.penalty.scores.is_movable(partner) {
                continue;
            }
            let Some(cbox) = self.prob.boxes.get(partner) else {
                continue;
            };
            let (lo, hi) = verify::box_bounds_i64(cbox);
            let old = self.vals.get(partner).copied().unwrap_or(0);
            let Some(new) =
                guard::implied_partner_target(edge, (first.col, first.new), (old, lo, hi))
                    .filter(|&new| new != old)
            else {
                continue;
            };

            let dv_a = match dv_first {
                Some(dv) => dv,
                None => {
                    let dv = self.violation_delta(first, frame);
                    self.set_value(first, frame);
                    dv_first = Some(dv);
                    dv
                }
            };
            let second = Step {
                col: partner,
                old,
                new,
            };
            let dv_b = self.violation_delta(second, frame);
            let saving = self
                .cutoff_pair_saving(first, second)
                .saturating_add(-(dv_a.saturating_add(dv_b)));
            if saving > 0 {
                frame.record(clock::CounterFamily::Polish, 1);
                let pair = GuardPair {
                    saving,
                    cover: self.scratch.hub_cover.get(partner),
                    prio: self
                        .structural_prio(first.col)
                        .saturating_add(self.structural_prio(partner)),
                    first,
                    second,
                };
                if best.as_ref().is_none_or(|b| pair.beats(b)) {
                    *best = Some(pair);
                }
            }
        }
        if dv_first.is_some() {
            let back = Step {
                col: first.col,
                old: first.new,
                new: first.old,
            };
            self.set_value(back, frame);
        }
    }

    /// Weighted violation change of `step`, charged by the rows of its column.
    fn violation_delta(&self, step: Step, frame: &mut clock::ClockFrame<'_>) -> i128 {
        frame.record(
            clock::CounterFamily::Polish,
            scoring::column_touches(self.prob.km, step.col),
        );
        self.inc.delta_weighted_violation(
            self.prob.km,
            step.col,
            step.old,
            step.new,
            &self.penalty.lin_weights,
        )
    }

    /// Sets the value and the row activities without touching any jump score.
    fn set_value(&mut self, step: Step, frame: &mut clock::ClockFrame<'_>) {
        if let Some(cell) = self.vals.get_mut(step.col) {
            *cell = step.new;
        }
        self.inc.update_column(
            self.prob.km,
            step.col,
            step.old,
            step.new,
            &self.vals,
            frame,
        );
    }

    /// Weighted cutoff violation that both steps together save.
    fn cutoff_pair_saving(&self, first: Step, second: Step) -> i128 {
        let Some(cut) = self.penalty.cutoff else {
            return 0;
        };
        let shift = |step: Step| {
            let coeff = self.prob.obj_coeffs.get(step.col).copied().unwrap_or(0);
            i128::from(coeff).saturating_mul(i128::from(step.new) - i128::from(step.old))
        };
        let cut_after = cut
            .act
            .saturating_add(shift(first))
            .saturating_add(shift(second));
        let now_v = i128::try_from(cut.violation_at(cut.act)).unwrap_or(0);
        let aft_v = i128::try_from(cut.violation_at(cut_after)).unwrap_or(0);

        i128::from(cut.weight).saturating_mul(now_v.saturating_sub(aft_v))
    }

    pub(super) fn escape_broken_row(
        &mut self,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let cut_broken = usize::from(
            self.penalty
                .cutoff
                .is_some_and(rows::CutoffRow::is_violated),
        );
        let total = self
            .inc
            .violated_linear_rows()
            .len()
            .saturating_add(self.inc.violated_indicator_rows().len())
            .saturating_add(self.inc.violated_cardinality_rows().len())
            .saturating_add(cut_broken);
        if total == 0 {
            return false;
        }

        let draw = usize::try_from(rng.next_u64() % (total as u64)).unwrap_or(0);
        let row_cols = self.broken_row_columns(draw, frame);
        if row_cols.is_empty() || frame.is_expired() {
            return false;
        }

        match self.best_landing(row_cols, frame) {
            Some(chosen) => self.apply_jump_move(chosen, frame),
            None => false,
        }
    }

    /// Movable columns of violated row `draw`, counted over linear, indicator and cardinality rows
    /// and then the objective cutoff.
    fn broken_row_columns(&mut self, draw: usize, frame: &mut clock::ClockFrame<'_>) -> Vec<usize> {
        let km = self.prob.km;
        let lin_len = self.inc.violated_linear_rows().len();
        let ind_end = lin_len + self.inc.violated_indicator_rows().len();
        let card_end = ind_end + self.inc.violated_cardinality_rows().len();
        self.scratch.visited.reset();
        let mut out: Vec<usize> = Vec::new();
        let mut scan_ops = 0_u64;
        if draw < lin_len {
            if let Some(&r) = self.inc.violated_linear_rows().get(draw) {
                for term in km.linear_terms(r) {
                    scan_ops = scan_ops.saturating_add(1);
                    self.visit_movable(term.column.slot(), &mut out);
                    if scan_ops.is_multiple_of(1_024) {
                        frame.record(clock::CounterFamily::Scan, 128);
                        if frame.is_expired() {
                            break;
                        }
                    }
                }
            }
        } else if draw < ind_end {
            if let Some(&ind_slot) = self.inc.violated_indicator_rows().get(draw - lin_len)
                && let Some(ind) = km.indicators().get(ind_slot)
            {
                scan_ops = scan_ops.saturating_add(1);
                self.visit_movable(ind.literal.slot(), &mut out);
                let terms = km.indicator_terms(ind_slot);
                let cols = terms.iter().map(|t| t.column.slot());
                self.gather_movable(cols, &mut out, &mut scan_ops, frame);
            }
        } else if draw < card_end {
            let slot = draw - ind_end;
            if let Some(&card_slot) = self.inc.violated_cardinality_rows().get(slot) {
                let cols = km.cardinality_columns(card_slot).iter().map(|c| c.slot());
                self.gather_movable(cols, &mut out, &mut scan_ops, frame);
            }
        } else {
            let terms = km.level_terms(self.prob.active_slot);
            let cols = terms.iter().map(|t| t.column.slot());
            self.gather_movable(cols, &mut out, &mut scan_ops, frame);
        }
        if scan_ops > 0 {
            frame.record(clock::CounterFamily::Polish, scan_ops.div_ceil(16).max(1));
        }

        out
    }

    fn gather_movable(
        &mut self,
        cols: impl Iterator<Item = usize>,
        out: &mut Vec<usize>,
        scan_ops: &mut u64,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        for col in cols {
            *scan_ops = scan_ops.saturating_add(1);
            self.visit_movable(col, out);
            if *scan_ops >= 64 {
                frame.record(clock::CounterFamily::Scan, 4);
                *scan_ops = 0;
                if frame.is_expired() {
                    break;
                }
            }
        }
    }

    fn visit_movable(&mut self, col: usize, out: &mut Vec<usize>) {
        if self.penalty.scores.is_movable(col) && self.scratch.visited.insert(col) {
            out.push(col);
        }
    }

    /// Relands `cols` and returns the one with the best jump score, ties to the lower column.
    fn best_landing(
        &mut self,
        cols: Vec<usize>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<usize> {
        let mut best: Option<(i128, usize)> = None;
        let mut rel_work = 0_u64;
        for c in cols {
            if frame.is_expired() {
                break;
            }
            rel_work = rel_work.saturating_add(self.reland_col(c));
            if rel_work >= 64 {
                frame.record(clock::CounterFamily::Polish, rel_work);
                rel_work = 0;
            }
            let scores = &self.penalty.scores;
            if scores.landings.get(c).copied().flatten().is_some() {
                let s = scores.scores.get(c).copied().unwrap_or(0);
                if best.is_none_or(|(bs, bc)| s > bs || (s == bs && c < bc)) {
                    best = Some((s, c));
                }
            }
        }
        if rel_work > 0 {
            frame.record(clock::CounterFamily::Polish, rel_work);
        }

        best.map(|(_, col)| col)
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
            let len = util::sat_u64(pool.len());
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
