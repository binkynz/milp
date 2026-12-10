//! Sparse `O(deg)` branch propagation over arbitrary linear, indicator, and cardinality rows.
//!
//! Replaces small-row (`terms <= 8`) approximations with incremental `O(deg)` watched/residual
//! `min_act`/`max_act` branch propagation across linear constraints of arbitrary length,
//! native indicators (`ActiveOn::{Zero, One}`), native cardinalities (`AtMost`, `AtLeast`,
//! `Equal`), and implication edges (used by both [`super::probing`] and [`super::cover`]).
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use milp_core::{clock, domain, problem};

use super::{disjunctive_eval, math, working};
use crate::kernel;

/// Tentative bound tightening derived inside one branch propagation run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BranchChange {
    /// Column slot tightened.
    pub col: u32,
    /// Tightened lower bound.
    pub lower: i64,
    /// Tightened upper bound.
    pub upper: i64,
}

/// Result of propagating one tentative binary literal branch `col = val`.
#[derive(Clone, Debug)]
pub enum BranchOutcome {
    /// Propagation finished without conflict under current bounds.
    Feasible {
        /// All columns tightened relative to global working boxes during this branch.
        changes: Vec<BranchChange>,
    },
    /// Constraint/cardinality/indicator conflict proved `col = val` infeasible.
    Infeasible {
        /// Optional witness constraint triggering the conflict.
        witness: Option<problem::constraint::Id>,
    },
    /// Active deterministic budget frame or cancellation token interrupted propagation.
    Interrupted,
}

/// Reusable sparse incremental workspace supporting O(deg) branch propagation.
pub struct SparseBranchEngine {
    num_cols: usize,
    base_row_spans: Vec<Option<math::Span>>,
    /// Stamp-isolated column bound overrides for zero-allocation O(touched) rollback.
    col_stamp: Vec<u32>,
    cur_col_stamp: u32,
    lo_override: Vec<i64>,
    hi_override: Vec<i64>,
    lo_open_override: Vec<bool>,
    hi_open_override: Vec<bool>,
    touched_cols: Vec<u32>,
    queued: Vec<u32>,
    queue: Vec<u32>,
    /// Incremental row residual spans under current branch (`row_stamp`-isolated).
    row_stamp: Vec<u32>,
    cur_row_stamp: u32,
    row_least: Vec<i128>,
    row_most: Vec<i128>,
    row_open_lo: Vec<usize>,
    row_open_hi: Vec<usize>,
    touched_rows: Vec<usize>,
    /// Snapshot of column contributions BEFORE last queue update per `(row, col)` delta!
    /// To make incremental residual updates O(deg) even when a column tightens multiple times,
    /// store committed `(lo_seen, hi_seen)` per queued flush!
    flushed_lo: Vec<i64>,
    flushed_hi: Vec<i64>,
    flushed_lo_open: Vec<bool>,
    flushed_hi_open: Vec<bool>,
    /// Local implied queue buffer.
    implied_buf: Vec<(u32, domain::Side, i64)>,
}

impl SparseBranchEngine {
    /// Precomputes base `O(nnz)` spans and allocates stamped O(deg) scratch buffers.
    pub fn new(ws: &working::Working, clock: &mut clock::DetClock) -> Self {
        let num_cols = ws.boxes.len();
        let num_rows = ws.rows.len();
        let mut base_row_spans = Vec::with_capacity(num_rows);
        let mut scan_ops = u64::try_from(num_cols).unwrap_or(u64::MAX);
        for row in &ws.rows {
            if row.live {
                scan_ops = scan_ops.saturating_add(u64::try_from(row.terms.len()).unwrap_or(0));
                base_row_spans.push(math::Span::over(&row.terms, &ws.boxes, &ws.opens));
            } else {
                base_row_spans.push(None);
            }
        }
        clock.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));

        let flushed_lo: Vec<i64> = ws.boxes.iter().map(|b| b.lower()).collect();
        let flushed_hi: Vec<i64> = ws.boxes.iter().map(|b| b.upper()).collect();
        let flushed_lo_open: Vec<bool> = ws.opens.iter().map(|o| o.lower_open).collect();
        let flushed_hi_open: Vec<bool> = ws.opens.iter().map(|o| o.upper_open).collect();

        Self {
            num_cols,
            base_row_spans,
            col_stamp: vec![0; num_cols],
            cur_col_stamp: 0,
            lo_override: vec![0; num_cols],
            hi_override: vec![0; num_cols],
            lo_open_override: vec![false; num_cols],
            hi_open_override: vec![false; num_cols],
            touched_cols: Vec::new(),
            queued: vec![0; num_cols],
            queue: Vec::new(),
            row_stamp: vec![0; num_rows],
            cur_row_stamp: 0,
            row_least: vec![0; num_rows],
            row_most: vec![0; num_rows],
            row_open_lo: vec![0; num_rows],
            row_open_hi: vec![0; num_rows],
            touched_rows: Vec::new(),
            flushed_lo,
            flushed_hi,
            flushed_lo_open,
            flushed_hi_open,
            implied_buf: Vec::new(),
        }
    }

    /// Refreshes global baseline snapshots after `ws` domains change permanently.
    pub fn refresh_base(&mut self, ws: &working::Working, clock: &mut clock::DetClock) {
        self.num_cols = ws.boxes.len();
        self.base_row_spans.clear();
        let mut scan_ops = 0_u64;
        for row in &ws.rows {
            if row.live {
                scan_ops = scan_ops.saturating_add(u64::try_from(row.terms.len()).unwrap_or(0));
                self.base_row_spans
                    .push(math::Span::over(&row.terms, &ws.boxes, &ws.opens));
            } else {
                self.base_row_spans.push(None);
            }
        }
        clock.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));
        if self.row_stamp.len() < ws.rows.len() {
            self.row_stamp.resize(ws.rows.len(), 0);
            self.row_least.resize(ws.rows.len(), 0);
            self.row_most.resize(ws.rows.len(), 0);
            self.row_open_lo.resize(ws.rows.len(), 0);
            self.row_open_hi.resize(ws.rows.len(), 0);
        }
    }

    fn begin_branch(&mut self) {
        if self.cur_col_stamp >= u32::MAX - 2 {
            self.col_stamp.fill(0);
            self.queued.fill(0);
            self.cur_col_stamp = 0;
        }
        self.cur_col_stamp = self.cur_col_stamp.saturating_add(1);
        self.touched_cols.clear();
        self.queue.clear();

        if self.cur_row_stamp >= u32::MAX - 2 {
            self.row_stamp.fill(0);
            self.cur_row_stamp = 0;
        }
        self.cur_row_stamp = self.cur_row_stamp.saturating_add(1);
        self.touched_rows.clear();
    }

    fn boxes_view<'a>(&'a self, ws: &'a working::Working) -> disjunctive_eval::BranchBoxes<'a> {
        disjunctive_eval::BranchBoxes {
            ws,
            col_stamp: &self.col_stamp,
            cur_col_stamp: self.cur_col_stamp,
            lo_override: &self.lo_override,
            hi_override: &self.hi_override,
            lo_open_override: &self.lo_open_override,
            hi_open_override: &self.hi_open_override,
        }
    }

    fn cur_box(&self, ws: &working::Working, slot: u32) -> Option<(i64, i64, bool, bool)> {
        self.boxes_view(ws).cur_box(slot)
    }

    fn tighten_branch_col(
        &mut self,
        ws: &working::Working,
        slot: u32,
        side: domain::Side,
        val: i64,
    ) -> Option<bool> {
        let idx = slot as usize;
        let (cur_lo, cur_hi, cur_lo_open, cur_hi_open) = self.cur_box(ws, slot)?;
        let (new_lo, new_lo_open) = match side {
            domain::Side::Lower => {
                if !cur_lo_open && val <= cur_lo {
                    (cur_lo, false)
                } else {
                    (val, false)
                }
            }
            domain::Side::Upper => (cur_lo, cur_lo_open),
        };
        let (new_hi, new_hi_open) = match side {
            domain::Side::Upper => {
                if !cur_hi_open && val >= cur_hi {
                    (cur_hi, false)
                } else {
                    (val, false)
                }
            }
            domain::Side::Lower => (cur_hi, cur_hi_open),
        };

        if !new_lo_open && !new_hi_open && new_lo > new_hi {
            return None; // Domain contradiction!
        }

        let changed = (new_lo_open != cur_lo_open)
            || (new_hi_open != cur_hi_open)
            || (!new_lo_open && new_lo != cur_lo)
            || (!new_hi_open && new_hi != cur_hi);
        if !changed {
            return Some(false);
        }

        if self.col_stamp.get(idx).copied() != Some(self.cur_col_stamp) {
            if let Some(st) = self.col_stamp.get_mut(idx) {
                *st = self.cur_col_stamp;
            }
            if let Some(fl) = self.flushed_lo.get_mut(idx) {
                *fl = cur_lo;
            }
            if let Some(fh) = self.flushed_hi.get_mut(idx) {
                *fh = cur_hi;
            }
            if let Some(flo) = self.flushed_lo_open.get_mut(idx) {
                *flo = cur_lo_open;
            }
            if let Some(fho) = self.flushed_hi_open.get_mut(idx) {
                *fho = cur_hi_open;
            }
            self.touched_cols.push(slot);
        }

        if let Some(slot_lo) = self.lo_override.get_mut(idx) {
            *slot_lo = new_lo;
        }
        if let Some(slot_hi) = self.hi_override.get_mut(idx) {
            *slot_hi = new_hi;
        }
        if let Some(slot_lo_o) = self.lo_open_override.get_mut(idx) {
            *slot_lo_o = new_lo_open;
        }
        if let Some(slot_hi_o) = self.hi_open_override.get_mut(idx) {
            *slot_hi_o = new_hi_open;
        }

        if self.queued.get(idx).copied() != Some(self.cur_col_stamp) {
            if let Some(q) = self.queued.get_mut(idx) {
                *q = self.cur_col_stamp;
            }
            self.queue.push(slot);
        }

        Some(true)
    }

    fn ensure_row_span(&mut self, r_idx: usize) -> Option<math::Span> {
        if self.row_stamp.get(r_idx).copied() == Some(self.cur_row_stamp) {
            return Some(math::Span {
                least: *self.row_least.get(r_idx)?,
                most: *self.row_most.get(r_idx)?,
                open_least: *self.row_open_lo.get(r_idx)?,
                open_most: *self.row_open_hi.get(r_idx)?,
            });
        }
        let base = (*self.base_row_spans.get(r_idx)?)?;
        if let Some(st) = self.row_stamp.get_mut(r_idx) {
            *st = self.cur_row_stamp;
        }
        if let Some(rl) = self.row_least.get_mut(r_idx) {
            *rl = base.least;
        }
        if let Some(rm) = self.row_most.get_mut(r_idx) {
            *rm = base.most;
        }
        if let Some(ol) = self.row_open_lo.get_mut(r_idx) {
            *ol = base.open_least;
        }
        if let Some(oh) = self.row_open_hi.get_mut(r_idx) {
            *oh = base.open_most;
        }
        self.touched_rows.push(r_idx);

        Some(base)
    }

    /// Probes tentative assumption `col = val` using `O(deg)` watched/residual propagation
    /// across linear rows (arbitrary length), native indicators, native cardinalities, and
    /// implication edges.
    pub fn probe_branch(
        &mut self,
        ws: &working::Working,
        implications: &kernel::structure::ImplicationTable,
        col: u32,
        val: i64,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> BranchOutcome {
        self.begin_branch();
        if self
            .tighten_branch_col(ws, col, domain::Side::Lower, val)
            .is_none()
            || self
                .tighten_branch_col(ws, col, domain::Side::Upper, val)
                .is_none()
        {
            return BranchOutcome::Infeasible { witness: None };
        }

        let mut head = 0_usize;
        while let Some(&c_slot) = self.queue.get(head) {
            head = head.saturating_add(1);
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return BranchOutcome::Interrupted;
            }
            let c_idx = c_slot as usize;
            if let Some(q) = self.queued.get_mut(c_idx) {
                *q = 0;
            }
            let Some((new_lo, new_hi, new_lo_o, new_hi_o)) = self.cur_box(ws, c_slot) else {
                continue;
            };
            let (Some(&old_lo), Some(&old_hi), Some(&old_lo_o), Some(&old_hi_o)) = (
                self.flushed_lo.get(c_idx),
                self.flushed_hi.get(c_idx),
                self.flushed_lo_open.get(c_idx),
                self.flushed_hi_open.get(c_idx),
            ) else {
                continue;
            };
            if let Some(fl) = self.flushed_lo.get_mut(c_idx) {
                *fl = new_lo;
            }
            if let Some(fh) = self.flushed_hi.get_mut(c_idx) {
                *fh = new_hi;
            }
            if let Some(flo) = self.flushed_lo_open.get_mut(c_idx) {
                *flo = new_lo_o;
            }
            if let Some(fho) = self.flushed_hi_open.get_mut(c_idx) {
                *fho = new_hi_o;
            }

            // 1. Direct binary implication edges.
            if !new_lo_o && !new_hi_o && new_lo == new_hi {
                let cid = problem::column::Id::new(c_slot);
                for &edge_idx in implications.edges_of(cid) {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return BranchOutcome::Interrupted;
                    }
                    let Some(edge) = implications.edges().get(edge_idx) else {
                        continue;
                    };
                    if edge.trigger.value == new_lo {
                        clock.record(clock::CounterFamily::Propagation, 1);
                        if self
                            .tighten_branch_col(
                                ws,
                                edge.implied.column.get(),
                                edge.implied.side,
                                edge.implied.value,
                            )
                            .is_none()
                        {
                            return BranchOutcome::Infeasible {
                                witness: edge.support,
                            };
                        }
                    }
                }
            }

            // 2. O(deg) incremental residual activity updates on incident linear rows (NO row length cap!).
            if let Some(inc_rows) = ws.row_inc.get(c_idx) {
                for &r_idx in inc_rows {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return BranchOutcome::Interrupted;
                    }
                    let Some(row) = ws.rows.get(r_idx) else {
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
                    let Some(mut span) = self.ensure_row_span(r_idx) else {
                        continue;
                    };
                    if !disjunctive_eval::apply_coeff_delta(
                        &mut span,
                        coeff,
                        (old_lo, old_hi, old_lo_o, old_hi_o),
                        (new_lo, new_hi, new_lo_o, new_hi_o),
                    ) {
                        continue;
                    }
                    if let Some(rl) = self.row_least.get_mut(r_idx) {
                        *rl = span.least;
                    }
                    if let Some(rm) = self.row_most.get_mut(r_idx) {
                        *rm = span.most;
                    }
                    if let Some(ol) = self.row_open_lo.get_mut(r_idx) {
                        *ol = span.open_least;
                    }
                    if let Some(oh) = self.row_open_hi.get_mut(r_idx) {
                        *oh = span.open_most;
                    }
                    clock.record(clock::CounterFamily::Propagation, 1);

                    if span.is_infeasible(row.lower, row.upper) {
                        return BranchOutcome::Infeasible {
                            witness: row.orig_id,
                        };
                    }

                    // Propagate tight slacks across arbitrary row lengths!
                    if !self.propagate_row_bounds(
                        ws,
                        disjunctive_eval::RowSpec {
                            terms: row.terms.as_slice(),
                            lower: row.lower,
                            upper: row.upper,
                        },
                        span,
                        clock,
                    ) {
                        return BranchOutcome::Infeasible {
                            witness: row.orig_id,
                        };
                    }
                }
            }

            // 3. Native indicator triggers & payload contrapositives across arbitrary row lengths!
            if !new_lo_o
                && !new_hi_o
                && new_lo == new_hi
                && let Some(lit_inds) = ws.ind_lit_inc.get(c_idx)
            {
                for &i_idx in lit_inds {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return BranchOutcome::Interrupted;
                    }
                    let Some(ind) = ws.indicators.get(i_idx) else {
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
                        if let Some(span) = self.boxes_view(ws).compute_branch_span(&ind.terms) {
                            clock.record(
                                clock::CounterFamily::Propagation,
                                u64::try_from(ind.terms.len().div_ceil(8).max(1)).unwrap_or(1),
                            );
                            if span.is_infeasible(ind.lower, ind.upper) {
                                return BranchOutcome::Infeasible {
                                    witness: ind.orig_id,
                                };
                            }
                            if !self.propagate_row_bounds(ws, row_spec, span, clock)
                                || !disjunctive_eval::check_activated_indicator_against_rows(
                                    self.boxes_view(ws),
                                    row_spec,
                                    cancel,
                                    clock,
                                )
                            {
                                return BranchOutcome::Infeasible {
                                    witness: ind.orig_id,
                                };
                            }
                        }
                    } else if !ind.active_on.matches_i64(new_lo)
                        && ind.mode.includes_only_if()
                        && let Some(span) = self.boxes_view(ws).compute_branch_span(&ind.terms)
                        && span.always_satisfied(ind.lower, ind.upper)
                    {
                        return BranchOutcome::Infeasible {
                            witness: ind.orig_id,
                        };
                    }
                }
            }

            if let Some(pay_inds) = ws.ind_pay_inc.get(c_idx) {
                for &i_idx in pay_inds {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return BranchOutcome::Interrupted;
                    }
                    let Some(ind) = ws.indicators.get(i_idx) else {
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
                    let Some(span) = self.boxes_view(ws).compute_branch_span(&ind.terms) else {
                        continue;
                    };
                    clock.record(
                        clock::CounterFamily::Propagation,
                        u64::try_from(ind.terms.len().div_ceil(8).max(1)).unwrap_or(1),
                    );
                    if span.is_infeasible(ind.lower, ind.upper) && ind.mode.includes_if() {
                        // Active payload impossible -> force literal OFF!
                        let off = ind.active_on.other().value();
                        if self
                            .tighten_branch_col(ws, ind.literal, domain::Side::Lower, off)
                            .is_none()
                            || self
                                .tighten_branch_col(ws, ind.literal, domain::Side::Upper, off)
                                .is_none()
                        {
                            return BranchOutcome::Infeasible {
                                witness: ind.orig_id,
                            };
                        }
                    } else if span.always_satisfied(ind.lower, ind.upper)
                        && ind.mode.includes_only_if()
                    {
                        let on = ind.active_on.value();
                        if self
                            .tighten_branch_col(ws, ind.literal, domain::Side::Lower, on)
                            .is_none()
                            || self
                                .tighten_branch_col(ws, ind.literal, domain::Side::Upper, on)
                                .is_none()
                        {
                            return BranchOutcome::Infeasible {
                                witness: ind.orig_id,
                            };
                        }
                    } else if let Some((lit_lo, lit_hi, false, false)) =
                        self.cur_box(ws, ind.literal)
                        && lit_lo == lit_hi
                        && ind.active_on.matches_i64(lit_lo)
                        && ind.mode.includes_if()
                    {
                        if span.is_infeasible(ind.lower, ind.upper) {
                            return BranchOutcome::Infeasible {
                                witness: ind.orig_id,
                            };
                        }
                        if !self.propagate_row_bounds(ws, row_spec, span, clock)
                            || !disjunctive_eval::check_activated_indicator_against_rows(
                                self.boxes_view(ws),
                                row_spec,
                                cancel,
                                clock,
                            )
                        {
                            return BranchOutcome::Infeasible {
                                witness: ind.orig_id,
                            };
                        }
                    }
                }
            }

            // 4. Native cardinality constraint propagation (`AtMost`, `AtLeast`, `Equal`).
            if let Some(cards) = ws.card_inc.get(c_idx) {
                for &k_idx in cards {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return BranchOutcome::Interrupted;
                    }
                    let Some(card) = ws.cardinalities.get(k_idx) else {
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
                        if let Some((mlo, mhi, false, false)) = self.cur_box(ws, member) {
                            if mlo == 1 && mhi == 1 {
                                ones = ones.saturating_add(1);
                            } else if mlo == 0 && mhi == 1 {
                                free_cols.push(member);
                            }
                        }
                    }
                    let free_u32 = u32::try_from(free_cols.len()).unwrap_or(u32::MAX);
                    match card.sense {
                        problem::constraint::CardinalitySense::AtMost => {
                            if ones > card.rhs {
                                return BranchOutcome::Infeasible {
                                    witness: card.orig_id,
                                };
                            }
                            if ones == card.rhs && !free_cols.is_empty() {
                                for m in free_cols {
                                    if self
                                        .tighten_branch_col(ws, m, domain::Side::Upper, 0)
                                        .is_none()
                                    {
                                        return BranchOutcome::Infeasible {
                                            witness: card.orig_id,
                                        };
                                    }
                                }
                            }
                        }
                        problem::constraint::CardinalitySense::AtLeast => {
                            if ones.saturating_add(free_u32) < card.rhs {
                                return BranchOutcome::Infeasible {
                                    witness: card.orig_id,
                                };
                            }
                            if ones.saturating_add(free_u32) == card.rhs && !free_cols.is_empty() {
                                for m in free_cols {
                                    if self
                                        .tighten_branch_col(ws, m, domain::Side::Lower, 1)
                                        .is_none()
                                    {
                                        return BranchOutcome::Infeasible {
                                            witness: card.orig_id,
                                        };
                                    }
                                }
                            }
                        }
                        problem::constraint::CardinalitySense::Equal => {
                            if ones > card.rhs || ones.saturating_add(free_u32) < card.rhs {
                                return BranchOutcome::Infeasible {
                                    witness: card.orig_id,
                                };
                            }
                            if ones == card.rhs && !free_cols.is_empty() {
                                for m in free_cols {
                                    if self
                                        .tighten_branch_col(ws, m, domain::Side::Upper, 0)
                                        .is_none()
                                    {
                                        return BranchOutcome::Infeasible {
                                            witness: card.orig_id,
                                        };
                                    }
                                }
                            } else if ones.saturating_add(free_u32) == card.rhs
                                && !free_cols.is_empty()
                            {
                                for m in free_cols {
                                    if self
                                        .tighten_branch_col(ws, m, domain::Side::Lower, 1)
                                        .is_none()
                                    {
                                        return BranchOutcome::Infeasible {
                                            witness: card.orig_id,
                                        };
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let changes: Vec<BranchChange> = self
            .touched_cols
            .iter()
            .filter_map(|&slot| {
                let (lo, hi, false, false) = self.cur_box(ws, slot)? else {
                    return None;
                };
                Some(BranchChange {
                    col: slot,
                    lower: lo,
                    upper: hi,
                })
            })
            .collect();

        BranchOutcome::Feasible { changes }
    }

    fn propagate_row_bounds(
        &mut self,
        ws: &working::Working,
        row: disjunctive_eval::RowSpec<'_>,
        span: math::Span,
        clock: &mut clock::DetClock,
    ) -> bool {
        let mut implied = std::mem::take(&mut self.implied_buf);
        disjunctive_eval::collect_row_implied(self.boxes_view(ws), row, span, &mut implied, clock);
        let mut ok = true;
        for i in 0..implied.len() {
            let Some(&(col, side, val)) = implied.get(i) else {
                continue;
            };
            if self.tighten_branch_col(ws, col, side, val).is_none() {
                ok = false;
                break;
            }
        }
        self.implied_buf = implied;
        ok
    }
}
