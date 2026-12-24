//! Stamped switch-group bound prober for conditional cover presolve reductions.

use milp_core::{clock, domain, problem};
use milp_model::kernel;

use crate::{disjunctive, disjunctive_eval, math, working};

/// Per-wave deduplication state for deferred row bound propagation inside [`SwitchProber`].
struct WaveState {
    wave_row_stamp: Vec<u32>,
    cur_wave_stamp: u32,
    wave_rows: Vec<usize>,
}

/// Column membership stamp for the active switch group inside [`SwitchProber`].
struct GroupStamp {
    group_col_stamp: Vec<u32>,
    cur_group_stamp: u32,
}

/// Per-call row scan-charge stamp so reused [`SwitchProber`] instances preserve identical
/// [`clock::DetClock`] metering while keeping cached base row spans.
struct ScanStamp {
    row_stamp: Vec<u32>,
    cur_stamp: u32,
}

impl ScanStamp {
    fn new(num_rows: usize) -> Self {
        Self {
            row_stamp: vec![0; num_rows],
            cur_stamp: 1,
        }
    }

    fn begin_call(&mut self, num_rows: usize) {
        if self.row_stamp.len() < num_rows {
            self.row_stamp.resize(num_rows, 0);
        }
        if self.cur_stamp >= u32::MAX - 2 {
            self.row_stamp.fill(0);
            self.cur_stamp = 0;
        }
        self.cur_stamp = self.cur_stamp.saturating_add(1);
    }

    fn take_charge(&mut self, r_idx: usize) -> bool {
        let Some(slot) = self.row_stamp.get_mut(r_idx) else {
            return false;
        };
        if *slot == self.cur_stamp {
            return false;
        }
        *slot = self.cur_stamp;
        true
    }
}

pub(crate) struct SwitchProber {
    pub(super) base_row_spans: Vec<Option<Option<math::Span>>>,
    /// Term-step bound per row, filled together with its base span.
    base_max_steps: Vec<i128>,
    pub(super) cols: disjunctive::stamp::StampedColBounds,
    pub(super) rows: disjunctive::stamp::StampedRowSpans,
    wave: WaveState,
    group: GroupStamp,
    scan: ScanStamp,
    pub(super) implied_buf: Vec<(u32, domain::Side, i64)>,
    free_cols_buf: Vec<u32>,
    dirty: bool,
}

impl SwitchProber {
    pub(super) fn new(ws: &working::Working) -> Self {
        let num_cols = ws.cols.boxes.len();
        let num_rows = ws.form.rows.len();

        Self {
            base_row_spans: vec![None; num_rows],
            base_max_steps: vec![i128::MAX; num_rows],
            cols: disjunctive::stamp::StampedColBounds::new(
                num_cols,
                disjunctive::stamp::ColBoundSnapshot::zeros(num_cols),
            ),
            rows: disjunctive::stamp::StampedRowSpans::new(num_rows),
            wave: WaveState {
                wave_row_stamp: vec![0; num_rows],
                cur_wave_stamp: 0,
                wave_rows: Vec::new(),
            },
            group: GroupStamp {
                group_col_stamp: vec![0; num_cols],
                cur_group_stamp: 0,
            },
            scan: ScanStamp::new(num_rows),
            implied_buf: Vec::new(),
            free_cols_buf: Vec::new(),
            dirty: false,
        }
    }

    pub(super) fn begin_group(&mut self, literals: &[(u32, i64)]) {
        if self.group.cur_group_stamp >= u32::MAX - 2 {
            self.group.group_col_stamp.fill(0);
            self.group.cur_group_stamp = 0;
        }
        self.group.cur_group_stamp = self.group.cur_group_stamp.saturating_add(1);
        for &(col, _) in literals {
            if let Some(st) = self.group.group_col_stamp.get_mut(col as usize) {
                *st = self.group.cur_group_stamp;
            }
        }
    }

    pub(super) fn is_group_col(&self, col: u32) -> bool {
        self.group.group_col_stamp.get(col as usize).copied() == Some(self.group.cur_group_stamp)
    }

    pub(crate) fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    pub(super) fn invalidate_base_spans(&mut self, ws: &working::Working) {
        if self.base_row_spans.len() < ws.form.rows.len() {
            self.base_row_spans.resize(ws.form.rows.len(), None);
        }
        self.base_row_spans.fill(None);
        self.scan.begin_call(ws.form.rows.len());
        self.dirty = false;
    }

    pub(super) fn sync_for_working(&mut self, ws: &working::Working) {
        let num_rows = ws.form.rows.len();
        let num_cols = ws.cols.boxes.len();
        if self.base_row_spans.len() < num_rows {
            self.base_row_spans.resize(num_rows, None);
            self.wave.wave_row_stamp.resize(num_rows, 0);
            self.rows.ensure_capacity(num_rows);
        }
        let prev_cols = self.group.group_col_stamp.len();
        if prev_cols < num_cols {
            self.group.group_col_stamp.resize(num_cols, 0);
            self.cols.extend_from_working(ws, prev_cols);
        }
        if self.dirty {
            self.base_row_spans.fill(None);
            self.dirty = false;
        }
        self.scan.begin_call(num_rows);
    }

    pub(super) fn begin_branch(&mut self) {
        self.cols.begin_branch();
        self.rows.begin_branch();
    }

    pub(super) fn ensure_row_span(
        &mut self,
        ws: &working::Working,
        r_idx: usize,
        clock: &mut clock::DetClock,
    ) -> Option<math::Span> {
        if self.rows.is_overflowed(r_idx) {
            return None;
        }
        if let Some(span) = self.rows.get_stamped(r_idx) {
            return Some(span);
        }
        let entry = self.base_row_spans.get(r_idx).copied()?;
        if self.scan.take_charge(r_idx) {
            let row = ws.form.rows.get(r_idx)?;
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
            );
        }
        let cached = match entry {
            Some(span_opt) => span_opt?,
            None => {
                let row = ws.form.rows.get(r_idx)?;
                let computed = math::Span::over(&row.terms, &ws.cols.boxes, &ws.cols.opens);
                if let Some(slot) = self.base_row_spans.get_mut(r_idx) {
                    *slot = Some(computed);
                }
                if self.base_max_steps.len() < self.base_row_spans.len() {
                    self.base_max_steps
                        .resize(self.base_row_spans.len(), i128::MAX);
                }
                if let Some(step) = self.base_max_steps.get_mut(r_idx) {
                    *step = disjunctive_eval::base_max_step(ws, &row.terms);
                }
                computed?
            }
        };
        let max_step = self.base_max_steps.get(r_idx).copied();
        self.rows
            .store(r_idx, cached, max_step.unwrap_or(i128::MAX));

        Some(cached)
    }

    /// Queues bounds implied by `row`, skipping the term scan when the step bound kept for
    /// `linear_row` shows that no term can tighten.
    pub(super) fn propagate_row_bounds(
        &mut self,
        ws: &working::Working,
        linear_row: Option<usize>,
        row: disjunctive_eval::RowSpec<'_>,
        span: math::Span,
        clock: &mut clock::DetClock,
    ) -> bool {
        if linear_row.is_some_and(|r| row.slack_covers(span, self.rows.max_step(r))) {
            return true;
        }
        let mut implied = std::mem::take(&mut self.implied_buf);
        let max_step = disjunctive_eval::collect_row_implied(
            self.cols.boxes_view(ws),
            row,
            span,
            &mut implied,
            clock,
        );
        if let Some(r) = linear_row {
            self.rows.set_max_step(r, max_step);
        }
        let mut ok = true;
        for i in 0..implied.len() {
            let Some(&(col, side, val)) = implied.get(i) else {
                continue;
            };
            if self.cols.tighten_branch_col(ws, col, side, val).is_none() {
                ok = false;
                break;
            }
        }
        self.implied_buf = implied;
        ok
    }

    pub(super) fn probe_branch(
        &mut self,
        ws: &working::Working,
        implications: &kernel::structure::ImplicationTable,
        col: u32,
        val: i64,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> disjunctive::BranchOutcome {
        self.begin_branch();
        if self
            .cols
            .tighten_branch_col(ws, col, domain::Side::Lower, val)
            .is_none()
            || self
                .cols
                .tighten_branch_col(ws, col, domain::Side::Upper, val)
                .is_none()
        {
            return disjunctive::BranchOutcome::Infeasible { witness: None };
        }

        let mut head = 0_usize;
        while head < self.cols.queue.len() {
            let wave_end = self.cols.queue.len();
            if self.wave.cur_wave_stamp >= u32::MAX - 2 {
                self.wave.wave_row_stamp.fill(0);
                self.wave.cur_wave_stamp = 0;
            }
            self.wave.cur_wave_stamp = self.wave.cur_wave_stamp.saturating_add(1);
            self.wave.wave_rows.clear();

            while head < wave_end {
                let Some(&c_slot) = self.cols.queue.get(head) else {
                    break;
                };
                head = head.saturating_add(1);
                if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                    return disjunctive::BranchOutcome::Interrupted;
                }
                let c_idx = c_slot as usize;
                let Some((old_box, new_box)) = self.cols.flush_col(ws, c_slot) else {
                    continue;
                };
                let (new_lo, new_hi, new_lo_o, new_hi_o) = new_box.as_tuple();

                if !new_lo_o && !new_hi_o && new_lo == new_hi {
                    let cid = problem::column::Id::new(c_slot);
                    for &edge_idx in implications.edges_of(cid) {
                        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                            return disjunctive::BranchOutcome::Interrupted;
                        }
                        let Some(edge) = implications.edges().get(edge_idx) else {
                            continue;
                        };
                        if edge.trigger.value == new_lo {
                            clock.record(clock::CounterFamily::Propagation, 1);
                            if self
                                .cols
                                .tighten_branch_col(
                                    ws,
                                    edge.implied.column.get(),
                                    edge.implied.side,
                                    edge.implied.value,
                                )
                                .is_none()
                            {
                                return disjunctive::BranchOutcome::Infeasible {
                                    witness: edge.support,
                                };
                            }
                        }
                    }
                }

                if let Some(inc_rows) = ws.inc.row_inc.get(c_idx) {
                    for &r_idx in inc_rows {
                        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                            return disjunctive::BranchOutcome::Interrupted;
                        }
                        let Some(row) = ws.form.rows.get(r_idx) else {
                            continue;
                        };
                        if !row.live {
                            continue;
                        }
                        let Some(coeff) = row
                            .terms
                            .binary_search_by_key(&c_slot, |&(s, _)| s)
                            .ok()
                            .and_then(|pos| row.terms.get(pos))
                            .map(|&(_, a)| a)
                        else {
                            continue;
                        };
                        let Some(mut span) = self.ensure_row_span(ws, r_idx, clock) else {
                            continue;
                        };
                        match disjunctive_eval::apply_coeff_delta(
                            &mut span,
                            coeff,
                            old_box.as_tuple(),
                            new_box.as_tuple(),
                        ) {
                            disjunctive_eval::DeltaOutcome::Updated => {}
                            disjunctive_eval::DeltaOutcome::Unchanged => continue,
                            disjunctive_eval::DeltaOutcome::Overflow => {
                                // Skip eager recomputation here because `self.cols.boxes_view(ws)`
                                // includes queued, unflushed overrides whose deltas would be
                                // applied a second time when popped later in this branch.
                                self.rows.mark_overflowed(r_idx);
                                continue;
                            }
                        }
                        self.rows.update(r_idx, span);
                        clock.record(clock::CounterFamily::Propagation, 1);
                        if span.is_infeasible(row.lower, row.upper) {
                            return disjunctive::BranchOutcome::Infeasible {
                                witness: row.orig_id,
                            };
                        }
                        if self.wave.wave_row_stamp.get(r_idx).copied()
                            != Some(self.wave.cur_wave_stamp)
                        {
                            if let Some(wst) = self.wave.wave_row_stamp.get_mut(r_idx) {
                                *wst = self.wave.cur_wave_stamp;
                            }
                            self.wave.wave_rows.push(r_idx);
                        }
                    }
                }

                if !new_lo_o
                    && !new_hi_o
                    && new_lo == new_hi
                    && let Some(lit_inds) = ws.inc.ind_lit_inc.get(c_idx)
                {
                    for &i_idx in lit_inds {
                        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                            return disjunctive::BranchOutcome::Interrupted;
                        }
                        let Some(ind) = ws.form.indicators.get(i_idx) else {
                            continue;
                        };
                        if !ind.live {
                            continue;
                        }
                        let row_spec = disjunctive_eval::RowSpec {
                            terms: &ind.terms,
                            lower: ind.lower,
                            upper: ind.upper,
                        };
                        if ind.active_on.matches_i64(new_lo) && ind.mode.includes_if() {
                            if let Some(span) =
                                self.cols.boxes_view(ws).compute_branch_span(&ind.terms)
                            {
                                clock.record(
                                    clock::CounterFamily::Propagation,
                                    u64::try_from(ind.terms.len().div_ceil(8).max(1)).unwrap_or(1),
                                );
                                if span.is_infeasible(ind.lower, ind.upper)
                                    || !self.propagate_row_bounds(ws, None, row_spec, span, clock)
                                    || !disjunctive_eval::check_activated_indicator_against_rows(
                                        self.cols.boxes_view(ws),
                                        row_spec,
                                        cancel,
                                        clock,
                                    )
                                {
                                    return disjunctive::BranchOutcome::Infeasible {
                                        witness: ind.orig_id,
                                    };
                                }
                            }
                        } else if !ind.active_on.matches_i64(new_lo)
                            && ind.mode.includes_only_if()
                            && let Some(span) =
                                self.cols.boxes_view(ws).compute_branch_span(&ind.terms)
                            && span.always_satisfied(ind.lower, ind.upper)
                        {
                            return disjunctive::BranchOutcome::Infeasible {
                                witness: ind.orig_id,
                            };
                        }
                    }
                }

                if let Some(pay_inds) = ws.inc.ind_pay_inc.get(c_idx) {
                    for &i_idx in pay_inds {
                        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                            return disjunctive::BranchOutcome::Interrupted;
                        }
                        let Some(ind) = ws.form.indicators.get(i_idx) else {
                            continue;
                        };
                        if !ind.live {
                            continue;
                        }
                        let row_spec = disjunctive_eval::RowSpec {
                            terms: &ind.terms,
                            lower: ind.lower,
                            upper: ind.upper,
                        };
                        let Some(span) = self.cols.boxes_view(ws).compute_branch_span(&ind.terms)
                        else {
                            continue;
                        };
                        clock.record(
                            clock::CounterFamily::Propagation,
                            u64::try_from(ind.terms.len().div_ceil(8).max(1)).unwrap_or(1),
                        );
                        if span.is_infeasible(ind.lower, ind.upper) && ind.mode.includes_if() {
                            let off = ind.active_on.other().value();
                            if self
                                .cols
                                .tighten_branch_col(ws, ind.literal, domain::Side::Lower, off)
                                .is_none()
                                || self
                                    .cols
                                    .tighten_branch_col(ws, ind.literal, domain::Side::Upper, off)
                                    .is_none()
                            {
                                return disjunctive::BranchOutcome::Infeasible {
                                    witness: ind.orig_id,
                                };
                            }
                        } else if span.always_satisfied(ind.lower, ind.upper)
                            && ind.mode.includes_only_if()
                        {
                            let on = ind.active_on.value();
                            if self
                                .cols
                                .tighten_branch_col(ws, ind.literal, domain::Side::Lower, on)
                                .is_none()
                                || self
                                    .cols
                                    .tighten_branch_col(ws, ind.literal, domain::Side::Upper, on)
                                    .is_none()
                            {
                                return disjunctive::BranchOutcome::Infeasible {
                                    witness: ind.orig_id,
                                };
                            }
                        } else if let Some((lit_lo, lit_hi, false, false)) =
                            self.cols.cur_box(ws, ind.literal)
                            && lit_lo == lit_hi
                            && ind.active_on.matches_i64(lit_lo)
                            && ind.mode.includes_if()
                            && (span.is_infeasible(ind.lower, ind.upper)
                                || !self.propagate_row_bounds(ws, None, row_spec, span, clock)
                                || !disjunctive_eval::check_activated_indicator_against_rows(
                                    self.cols.boxes_view(ws),
                                    row_spec,
                                    cancel,
                                    clock,
                                ))
                        {
                            return disjunctive::BranchOutcome::Infeasible {
                                witness: ind.orig_id,
                            };
                        }
                    }
                }

                if let Some(cards) = ws.inc.card_inc.get(c_idx) {
                    for &k_idx in cards {
                        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                            return disjunctive::BranchOutcome::Interrupted;
                        }
                        let Some(card) = ws.form.cardinalities.get(k_idx) else {
                            continue;
                        };
                        if !card.live {
                            continue;
                        }
                        clock.record(
                            clock::CounterFamily::Propagation,
                            u64::try_from(card.columns.len().div_ceil(8).max(1)).unwrap_or(1),
                        );
                        let mut ones = 0_u32;
                        let mut free_cols = std::mem::take(&mut self.free_cols_buf);
                        free_cols.clear();
                        for &member in &card.columns {
                            if let Some((mlo, mhi, false, false)) = self.cols.cur_box(ws, member) {
                                if mlo == 1 && mhi == 1 {
                                    ones = ones.saturating_add(1);
                                } else if mlo == 0 && mhi == 1 {
                                    free_cols.push(member);
                                }
                            }
                        }
                        let free_u32 = u32::try_from(free_cols.len()).unwrap_or(u32::MAX);
                        let (force_lo, force_hi) = match card.sense {
                            problem::constraint::CardinalitySense::AtMost => {
                                if ones > card.rhs {
                                    self.free_cols_buf = free_cols;
                                    return disjunctive::BranchOutcome::Infeasible {
                                        witness: card.orig_id,
                                    };
                                }
                                (false, ones == card.rhs)
                            }
                            problem::constraint::CardinalitySense::AtLeast => {
                                if ones.saturating_add(free_u32) < card.rhs {
                                    self.free_cols_buf = free_cols;
                                    return disjunctive::BranchOutcome::Infeasible {
                                        witness: card.orig_id,
                                    };
                                }
                                (ones.saturating_add(free_u32) == card.rhs, false)
                            }
                            problem::constraint::CardinalitySense::Equal => {
                                if ones > card.rhs || ones.saturating_add(free_u32) < card.rhs {
                                    self.free_cols_buf = free_cols;
                                    return disjunctive::BranchOutcome::Infeasible {
                                        witness: card.orig_id,
                                    };
                                }
                                (ones.saturating_add(free_u32) == card.rhs, ones == card.rhs)
                            }
                        };
                        if (force_lo || force_hi) && !free_cols.is_empty() {
                            let side = if force_hi {
                                domain::Side::Upper
                            } else {
                                domain::Side::Lower
                            };
                            let val_to_set = i64::from(!force_hi);
                            for &m in &free_cols {
                                if self
                                    .cols
                                    .tighten_branch_col(ws, m, side, val_to_set)
                                    .is_none()
                                {
                                    self.free_cols_buf = free_cols;
                                    return disjunctive::BranchOutcome::Infeasible {
                                        witness: card.orig_id,
                                    };
                                }
                            }
                        }
                        self.free_cols_buf = free_cols;
                    }
                }
            }

            let wave_count = self.wave.wave_rows.len();
            for wi in 0..wave_count {
                if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                    return disjunctive::BranchOutcome::Interrupted;
                }
                let Some(&r_idx) = self.wave.wave_rows.get(wi) else {
                    continue;
                };
                let Some(row) = ws.form.rows.get(r_idx) else {
                    continue;
                };
                let Some(span) = self.ensure_row_span(ws, r_idx, clock) else {
                    continue;
                };
                if span.is_infeasible(row.lower, row.upper) {
                    return disjunctive::BranchOutcome::Infeasible {
                        witness: row.orig_id,
                    };
                }
                let need_u = row
                    .upper
                    .is_some_and(|u| span.open_most > 0 || span.most > u)
                    && span.open_least <= 1;
                let need_l = row
                    .lower
                    .is_some_and(|l| span.open_least > 0 || span.least < l)
                    && span.open_most <= 1;
                if need_u || need_l {
                    let eff_spec = disjunctive_eval::RowSpec {
                        terms: row.terms.as_slice(),
                        lower: if need_l { row.lower } else { None },
                        upper: if need_u { row.upper } else { None },
                    };
                    if !self.propagate_row_bounds(ws, Some(r_idx), eff_spec, span, clock) {
                        return disjunctive::BranchOutcome::Infeasible {
                            witness: row.orig_id,
                        };
                    }
                }
            }
        }

        let changes: Vec<disjunctive::BranchChange> = self
            .cols
            .touched_cols
            .iter()
            .filter_map(|&slot| {
                let (lo, hi, false, false) = self.cols.cur_box(ws, slot)? else {
                    return None;
                };
                Some(disjunctive::BranchChange {
                    col: slot,
                    lower: lo,
                    upper: hi,
                })
            })
            .collect();

        disjunctive::BranchOutcome::Feasible { changes }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};
    use milp_model::kernel;

    use crate::{disjunctive, working};

    #[test]
    fn switch_prober_marks_row_overflowed_when_delta_and_recompute_overflow() {
        const COEFF: i64 = 9_000_000_000_000_000_000;
        const B: i64 = domain::BOUND_LIMIT;
        const N_FIXED: usize = 2_098;
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let y = b.add_binary().expect("y");
        let x1 = b
            .sided(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Finite(-B),
                    problem::column::Integrality::Continuous,
                )
                .expect("x1"),
            )
            .expect("add x1");
        let mut terms = Vec::with_capacity(N_FIXED + 2);
        terms.push((x1, 1_i64));
        for _ in 0..N_FIXED {
            let z = b.add_continuous(B, B).expect("z");
            terms.push((z, 1_i64));
        }
        let x0 = b.add_continuous(0, B).expect("x0");
        terms.push((x0, 1_i64));
        b.add_linear(
            terms,
            problem::scalar::LinearRange::le(i64::MAX),
            problem::constraint::Origin::Model(tag),
        )
        .expect("r0");
        b.add_linear(
            [(x0, 1_i64), (y, -1_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("r1");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(y, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        if let Some(r0) = ws.form.rows.get_mut(0) {
            for (_, coeff) in &mut r0.terms {
                *coeff = COEFF;
            }
        }
        let y_slot = u32::try_from(y.slot()).expect("y_slot");
        if let Some(r1) = ws.form.rows.get_mut(1) {
            for (slot, coeff) in &mut r1.terms {
                if *slot == y_slot {
                    *coeff = -B;
                }
            }
        }

        let imp = kernel::structure::ImplicationTable::new();
        let mut prober = super::SwitchProber::new(&ws);
        let out = prober.probe_branch(&ws, &imp, y_slot, 1, None, &mut clk);
        assert!(matches!(out, disjunctive::BranchOutcome::Feasible { .. }));
        assert!(prober.rows.is_overflowed(0));
        assert!(prober.ensure_row_span(&ws, 0, &mut clk).is_none());

        prober.begin_branch();
        assert!(!prober.rows.is_overflowed(0));
    }

    #[test]
    fn switch_prober_queued_override_overflow_avoids_false_infeasibility() {
        const COEFF: i64 = 9_000_000_000_000_000_000;
        const B: i64 = domain::BOUND_LIMIT;
        const N_FIXED: usize = 2_098;
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let y = b.add_binary().expect("y");
        let x0 = b.add_continuous(0, B).expect("x0");
        let x1 = b
            .sided(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Finite(-B),
                    problem::column::Integrality::Continuous,
                )
                .expect("x1"),
            )
            .expect("add x1");
        let x2 = b
            .sided(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Finite(0),
                    problem::column::Integrality::Continuous,
                )
                .expect("x2"),
            )
            .expect("add x2");
        let mut terms = Vec::with_capacity(N_FIXED + 3);
        terms.push((x0, 1_i64));
        terms.push((x1, 1_i64));
        terms.push((x2, 1_i64));
        for _ in 0..N_FIXED {
            let z = b.add_continuous(B, B).expect("z");
            terms.push((z, 1_i64));
        }
        b.add_linear(
            terms,
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("r0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(y, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let x2_slot = u32::try_from(x2.slot()).expect("x2_slot");
        if let Some(r0) = ws.form.rows.get_mut(0) {
            for (slot, coeff) in &mut r0.terms {
                if *slot != x2_slot {
                    *coeff = COEFF;
                }
            }
        }

        // Queue x0 (overflows apply_coeff_delta) before x1 (closes open lower bound)
        // while x2 remains open below so r0 stays feasible.
        let mut imp = kernel::structure::ImplicationTable::new();
        let validity = kernel::structure::global_validity();
        imp.insert(kernel::structure::ImplicationEdge {
            trigger: kernel::trail::Literal::lower(y, 1),
            implied: kernel::trail::Literal::lower(x0, B),
            support: None,
            validity,
        });
        imp.insert(kernel::structure::ImplicationEdge {
            trigger: kernel::trail::Literal::lower(y, 1),
            implied: kernel::trail::Literal::lower(x1, -B),
            support: None,
            validity,
        });

        let y_slot = u32::try_from(y.slot()).expect("y_slot");
        let mut prober = super::SwitchProber::new(&ws);
        let out = prober.probe_branch(&ws, &imp, y_slot, 1, None, &mut clk);
        assert!(matches!(out, disjunctive::BranchOutcome::Feasible { .. }));
        assert!(prober.rows.is_overflowed(0));
        assert!(prober.ensure_row_span(&ws, 0, &mut clk).is_none());
    }
}
