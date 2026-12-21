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

pub(super) struct SwitchProber {
    pub(super) base_row_spans: Vec<Option<Option<math::Span>>>,
    pub(super) cols: disjunctive::stamp::StampedColBounds,
    pub(super) rows: disjunctive::stamp::StampedRowSpans,
    wave: WaveState,
    group: GroupStamp,
    pub(super) implied_buf: Vec<(u32, domain::Side, i64)>,
}

impl SwitchProber {
    pub(super) fn new(ws: &working::Working) -> Self {
        let num_cols = ws.cols.boxes.len();
        let num_rows = ws.form.rows.len();

        Self {
            base_row_spans: vec![None; num_rows],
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
            implied_buf: Vec::new(),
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

    pub(super) fn invalidate_base_spans(&mut self, ws: &working::Working) {
        if self.base_row_spans.len() < ws.form.rows.len() {
            self.base_row_spans.resize(ws.form.rows.len(), None);
        }
        self.base_row_spans.fill(None);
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
        if let Some(span) = self.rows.get_stamped(r_idx) {
            return Some(span);
        }
        let cached = match self.base_row_spans.get(r_idx).copied()? {
            Some(span_opt) => span_opt?,
            None => {
                let row = ws.form.rows.get(r_idx)?;
                clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
                );
                let computed = math::Span::over(&row.terms, &ws.cols.boxes, &ws.cols.opens);
                if let Some(slot) = self.base_row_spans.get_mut(r_idx) {
                    *slot = Some(computed);
                }
                computed?
            }
        };
        self.rows.store(r_idx, cached);

        Some(cached)
    }

    pub(super) fn propagate_row_bounds(
        &mut self,
        ws: &working::Working,
        row: disjunctive_eval::RowSpec<'_>,
        span: math::Span,
        clock: &mut clock::DetClock,
    ) -> bool {
        let mut implied = std::mem::take(&mut self.implied_buf);
        disjunctive_eval::collect_row_implied(
            self.cols.boxes_view(ws),
            row,
            span,
            &mut implied,
            clock,
        );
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
                        if !disjunctive_eval::apply_coeff_delta(
                            &mut span,
                            coeff,
                            old_box.as_tuple(),
                            new_box.as_tuple(),
                        ) {
                            continue;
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
                                    || !self.propagate_row_bounds(ws, row_spec, span, clock)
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
                                || !self.propagate_row_bounds(ws, row_spec, span, clock)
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
                        let mut free_cols = Vec::new();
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
                                    return disjunctive::BranchOutcome::Infeasible {
                                        witness: card.orig_id,
                                    };
                                }
                                (false, ones == card.rhs)
                            }
                            problem::constraint::CardinalitySense::AtLeast => {
                                if ones.saturating_add(free_u32) < card.rhs {
                                    return disjunctive::BranchOutcome::Infeasible {
                                        witness: card.orig_id,
                                    };
                                }
                                (ones.saturating_add(free_u32) == card.rhs, false)
                            }
                            problem::constraint::CardinalitySense::Equal => {
                                if ones > card.rhs || ones.saturating_add(free_u32) < card.rhs {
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
                            for m in free_cols {
                                if self
                                    .cols
                                    .tighten_branch_col(ws, m, side, val_to_set)
                                    .is_none()
                                {
                                    return disjunctive::BranchOutcome::Infeasible {
                                        witness: card.orig_id,
                                    };
                                }
                            }
                        }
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
                    if !self.propagate_row_bounds(ws, eff_spec, span, clock) {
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
