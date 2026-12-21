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

pub(crate) mod stamp;

use milp_core::{clock, domain, problem};
use milp_model::kernel;

use super::{disjunctive_eval, math, working};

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

/// Scratch state for incremental row-span refreshes and local implication collection.
struct RowRefreshState {
    touched_rows: Vec<usize>,
    refresh_row_stamp: Vec<u32>,
    cur_refresh_stamp: u32,
    implied_buf: Vec<(u32, domain::Side, i64)>,
}

/// Reusable sparse incremental workspace supporting O(deg) branch propagation.
pub struct SparseBranchEngine {
    num_cols: usize,
    base_row_spans: Vec<Option<math::Span>>,
    /// Stamp-isolated column bound overrides and queue for zero-allocation rollback.
    cols: stamp::StampedColBounds,
    /// Incremental row residual spans under the current branch.
    rows: stamp::StampedRowSpans,
    /// Row-refresh deduplication and local implied-bound scratch buffers.
    refresh: RowRefreshState,
    /// Global working bounds snapshot synchronized with `base_row_spans`.
    base_bounds: stamp::ColBoundSnapshot,
}

impl SparseBranchEngine {
    /// Precomputes base `O(nnz)` spans and allocates stamped O(deg) scratch buffers.
    pub fn new(ws: &working::Working, clock: &mut clock::DetClock) -> Self {
        let num_cols = ws.cols.boxes.len();
        let num_rows = ws.form.rows.len();
        let mut base_row_spans = Vec::with_capacity(num_rows);
        let mut scan_ops = u64::try_from(num_cols).unwrap_or(u64::MAX);
        for row in &ws.form.rows {
            if row.live {
                scan_ops = scan_ops.saturating_add(u64::try_from(row.terms.len()).unwrap_or(0));
                base_row_spans.push(math::Span::over(&row.terms, &ws.cols.boxes, &ws.cols.opens));
            } else {
                base_row_spans.push(None);
            }
        }
        clock.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));

        let flushed = stamp::ColBoundSnapshot::from_working(ws);
        let base_bounds = flushed.clone();

        Self {
            num_cols,
            base_row_spans,
            cols: stamp::StampedColBounds::new(num_cols, flushed),
            rows: stamp::StampedRowSpans::new(num_rows),
            refresh: RowRefreshState {
                touched_rows: Vec::new(),
                refresh_row_stamp: vec![0; num_rows],
                cur_refresh_stamp: 0,
                implied_buf: Vec::new(),
            },
            base_bounds,
        }
    }

    fn ensure_col_capacity(&mut self, ws: &working::Working) {
        let new_cols = ws.cols.boxes.len();
        if new_cols <= self.num_cols {
            return;
        }
        self.cols.extend_from_working(ws, self.num_cols);
        self.base_bounds.extend_from_working(ws, self.num_cols);
        self.num_cols = new_cols;
    }

    fn ensure_row_capacity(&mut self, num_rows: usize) {
        self.rows.ensure_capacity(num_rows);
        if self.refresh.refresh_row_stamp.len() < num_rows {
            self.refresh.refresh_row_stamp.resize(num_rows, 0);
        }
    }

    /// Refreshes global baseline snapshots after `ws` domains or rows change permanently.
    pub fn refresh_base(&mut self, ws: &working::Working, clock: &mut clock::DetClock) {
        self.ensure_col_capacity(ws);
        self.base_row_spans.clear();
        let mut scan_ops = 0_u64;
        for row in &ws.form.rows {
            if row.live {
                scan_ops = scan_ops.saturating_add(u64::try_from(row.terms.len()).unwrap_or(0));
                self.base_row_spans.push(math::Span::over(
                    &row.terms,
                    &ws.cols.boxes,
                    &ws.cols.opens,
                ));
            } else {
                self.base_row_spans.push(None);
            }
        }
        self.base_bounds.sync_from_working(ws);
        clock.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));
        self.ensure_row_capacity(ws.form.rows.len());
    }

    /// Incrementally updates cached base row spans for columns whose global bounds changed
    /// (plus any newly appended rows) in `O(sum deg(c))` work units instead of `O(nnz)`.
    pub fn refresh_changed_cols(
        &mut self,
        ws: &working::Working,
        changed_cols: &[u32],
        clock: &mut clock::DetClock,
    ) {
        self.refresh_incremental(ws, changed_cols, &[], clock);
    }

    /// Incrementally updates cached base row spans for bound-changed columns, columns whose
    /// affine substitution rewrote incident linear rows, and any newly appended rows.
    pub fn refresh_incremental(
        &mut self,
        ws: &working::Working,
        changed_cols: &[u32],
        rewritten_cols: &[u32],
        clock: &mut clock::DetClock,
    ) {
        self.ensure_col_capacity(ws);
        let prev_rows = self.base_row_spans.len();
        let cur_rows = ws.form.rows.len();
        self.ensure_row_capacity(cur_rows);

        if self.refresh.cur_refresh_stamp >= u32::MAX - 2 {
            self.refresh.refresh_row_stamp.fill(0);
            self.refresh.cur_refresh_stamp = 0;
        }
        self.refresh.cur_refresh_stamp = self.refresh.cur_refresh_stamp.saturating_add(1);
        let cur_refresh = self.refresh.cur_refresh_stamp;

        let mut scan_ops = 0_u64;

        // 1. Compute base spans for any newly appended rows (e.g., binary equivalences).
        if cur_rows > prev_rows {
            for (offset, row) in ws
                .form
                .rows
                .get(prev_rows..cur_rows)
                .unwrap_or(&[])
                .iter()
                .enumerate()
            {
                let r_idx = prev_rows.saturating_add(offset);
                if let Some(st) = self.refresh.refresh_row_stamp.get_mut(r_idx) {
                    *st = cur_refresh;
                }
                if row.live {
                    scan_ops = scan_ops.saturating_add(u64::try_from(row.terms.len()).unwrap_or(0));
                    self.base_row_spans.push(math::Span::over(
                        &row.terms,
                        &ws.cols.boxes,
                        &ws.cols.opens,
                    ));
                } else {
                    self.base_row_spans.push(None);
                }
            }
        }

        // 2. Recompute base spans once per unique row rewritten by affine column substitution.
        for &agg_slot in rewritten_cols {
            let Some(inc_rows) = ws.inc.row_inc.get(agg_slot as usize) else {
                continue;
            };
            for &r_idx in inc_rows {
                if self.refresh.refresh_row_stamp.get(r_idx).copied() == Some(cur_refresh) {
                    continue;
                }
                if let Some(st) = self.refresh.refresh_row_stamp.get_mut(r_idx) {
                    *st = cur_refresh;
                }
                let Some(row) = ws.form.rows.get(r_idx) else {
                    continue;
                };
                let next_span = if row.live {
                    scan_ops = scan_ops.saturating_add(u64::try_from(row.terms.len()).unwrap_or(0));
                    math::Span::over(&row.terms, &ws.cols.boxes, &ws.cols.opens)
                } else {
                    None
                };
                if let Some(slot_span) = self.base_row_spans.get_mut(r_idx) {
                    *slot_span = next_span;
                }
            }
        }

        // 3. Apply O(deg(c)) coefficient deltas across incident rows for bound-changed columns.
        for &c_slot in changed_cols {
            let c_idx = c_slot as usize;
            let (Some(&b), Some(&o)) = (ws.cols.boxes.get(c_idx), ws.cols.opens.get(c_idx)) else {
                continue;
            };
            let new_box = (b.lower(), b.upper(), o.lower_open, o.upper_open);
            let Some(old_box) = self.base_bounds.get(c_idx) else {
                continue;
            };
            if old_box == new_box {
                continue;
            }
            self.base_bounds.set(c_idx, new_box);

            if let Some(inc_rows) = ws.inc.row_inc.get(c_idx) {
                for &r_idx in inc_rows {
                    if self.refresh.refresh_row_stamp.get(r_idx).copied() == Some(cur_refresh) {
                        continue;
                    }
                    let Some(row) = ws.form.rows.get(r_idx) else {
                        continue;
                    };
                    if !row.live {
                        if let Some(slot_span) = self.base_row_spans.get_mut(r_idx) {
                            *slot_span = None;
                        }
                        continue;
                    }
                    scan_ops = scan_ops.saturating_add(1);
                    let Some(coeff) = row
                        .terms
                        .binary_search_by_key(&c_slot, |&(s, _)| s)
                        .ok()
                        .and_then(|pos| row.terms.get(pos))
                        .map(|&(_, a)| a)
                    else {
                        continue;
                    };
                    if let Some(Some(span)) = self.base_row_spans.get_mut(r_idx) {
                        let _ = disjunctive_eval::apply_coeff_delta(span, coeff, old_box, new_box);
                    }
                }
            }
        }

        if scan_ops > 0 || cur_rows > prev_rows {
            clock.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));
        }
    }

    fn begin_branch(&mut self) {
        self.cols.begin_branch();
        self.rows.begin_branch();
        self.refresh.touched_rows.clear();
    }

    fn ensure_row_span(&mut self, r_idx: usize) -> Option<math::Span> {
        if let Some(span) = self.rows.get_stamped(r_idx) {
            return Some(span);
        }
        let base = (*self.base_row_spans.get(r_idx)?)?;
        self.rows.store(r_idx, base);
        self.refresh.touched_rows.push(r_idx);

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
            .cols
            .tighten_branch_col(ws, col, domain::Side::Lower, val)
            .is_none()
            || self
                .cols
                .tighten_branch_col(ws, col, domain::Side::Upper, val)
                .is_none()
        {
            return BranchOutcome::Infeasible { witness: None };
        }

        let mut head = 0_usize;
        while let Some(&c_slot) = self.cols.queue.get(head) {
            head = head.saturating_add(1);
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return BranchOutcome::Interrupted;
            }
            let c_idx = c_slot as usize;
            let Some((old_box, new_box)) = self.cols.flush_col(ws, c_slot) else {
                continue;
            };
            let (new_lo, new_hi, new_lo_o, new_hi_o) = new_box;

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
                            .cols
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
            if let Some(inc_rows) = ws.inc.row_inc.get(c_idx) {
                for &r_idx in inc_rows {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return BranchOutcome::Interrupted;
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
                    let Some(mut span) = self.ensure_row_span(r_idx) else {
                        continue;
                    };
                    if !disjunctive_eval::apply_coeff_delta(&mut span, coeff, old_box, new_box) {
                        continue;
                    }
                    self.rows.update(r_idx, span);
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
                && let Some(lit_inds) = ws.inc.ind_lit_inc.get(c_idx)
            {
                for &i_idx in lit_inds {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return BranchOutcome::Interrupted;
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
                        if let Some(span) = self.cols.boxes_view(ws).compute_branch_span(&ind.terms)
                        {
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
                                    self.cols.boxes_view(ws),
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
                        && let Some(span) = self.cols.boxes_view(ws).compute_branch_span(&ind.terms)
                        && span.always_satisfied(ind.lower, ind.upper)
                    {
                        return BranchOutcome::Infeasible {
                            witness: ind.orig_id,
                        };
                    }
                }
            }

            if let Some(pay_inds) = ws.inc.ind_pay_inc.get(c_idx) {
                for &i_idx in pay_inds {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return BranchOutcome::Interrupted;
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
                        // Active payload impossible -> force literal OFF!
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
                            return BranchOutcome::Infeasible {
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
                            return BranchOutcome::Infeasible {
                                witness: ind.orig_id,
                            };
                        }
                    } else if let Some((lit_lo, lit_hi, false, false)) =
                        self.cols.cur_box(ws, ind.literal)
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
                                self.cols.boxes_view(ws),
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
            if let Some(cards) = ws.inc.card_inc.get(c_idx) {
                for &k_idx in cards {
                    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                        return BranchOutcome::Interrupted;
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
                                        .cols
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
                                        .cols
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
                                        .cols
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
                                        .cols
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
            .cols
            .touched_cols
            .iter()
            .filter_map(|&slot| {
                let (lo, hi, false, false) = self.cols.cur_box(ws, slot)? else {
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
        let mut implied = std::mem::take(&mut self.refresh.implied_buf);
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
        self.refresh.implied_buf = implied;
        ok
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};
    use milp_model::kernel;

    use crate::{record, working};

    fn build_mixed_dense_sparse_problem(n_rows: usize, n_cols: usize) -> problem::Problem {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let mut cols = Vec::with_capacity(n_cols);
        for c in 0..n_cols {
            let cid = if c % 5 == 0 {
                b.add_binary().expect("bin")
            } else if c % 5 == 1 {
                b.add_integer(-10, 20).expect("int")
            } else if c % 5 == 2 {
                // Free lower, finite upper (tests open_least / open_most transitions).
                b.sided(
                    problem::column::Column::sided(
                        problem::column::Side::Free,
                        problem::column::Side::Finite(50),
                        problem::column::Integrality::Continuous,
                    )
                    .expect("col"),
                )
                .expect("free_lo")
            } else if c % 5 == 3 {
                // Finite lower, free upper.
                b.sided(
                    problem::column::Column::sided(
                        problem::column::Side::Finite(-20),
                        problem::column::Side::Free,
                        problem::column::Integrality::Continuous,
                    )
                    .expect("col"),
                )
                .expect("free_hi")
            } else {
                b.add_continuous(0, 100).expect("cont")
            };
            cols.push(cid);
        }
        // Row 0..n_rows-1: sparse 3-term rows touching distinct regions.
        for r in 0..n_rows.saturating_sub(1) {
            let c0 = cols.get(r % n_cols).copied().expect("c0");
            let c1 = cols.get((r * 3 + 1) % n_cols).copied().expect("c1");
            let c2 = cols.get((r * 7 + 2) % n_cols).copied().expect("c2");
            let mut terms = vec![(c0, 2_i64), (c1, -3_i64), (c2, 5_i64)];
            terms.sort_by_key(|&(id, _)| id.slot());
            terms.dedup_by(|a, b| {
                if a.0 == b.0 {
                    b.1 = b.1.saturating_add(a.1);
                    true
                } else {
                    false
                }
            });
            b.add_linear(
                terms,
                problem::scalar::LinearRange::between(-500_i64, 500_i64).expect("range"),
                problem::constraint::Origin::Model(tag),
            )
            .expect("sparse_row");
        }
        // Final dense row touching every column.
        let dense_terms: Vec<_> = cols
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, if i % 2 == 0 { 1_i64 } else { -2_i64 }))
            .collect();
        b.add_linear(
            dense_terms,
            problem::scalar::LinearRange::le(10_000_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("dense_row");

        b.add_level(
            problem::objective::Sense::Minimize,
            [(cols.first().copied().expect("c0"), 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        b.build().expect("prob")
    }

    #[test]
    fn refresh_changed_cols_matches_refresh_base_across_dense_and_sparse_scaling() {
        for &(n_rows, n_cols) in &[(16_usize, 12_usize), (64, 40), (200, 80)] {
            let prob = build_mixed_dense_sparse_problem(n_rows, n_cols);
            let mut clk_inc =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut clk_full =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut ws = working::Working::from_problem(&prob, None, &mut clk_inc).expect("ws");
            let imp = kernel::structure::ImplicationTable::new();

            let mut eng_inc = super::SparseBranchEngine::new(&ws, &mut clk_inc);
            let mut eng_full = super::SparseBranchEngine::new(&ws, &mut clk_full);

            // Tighten bounded binary, integer, and open-ended columns.
            let mut changed = Vec::new();
            for c in [0_u32, 1, 2, 3, 5] {
                if c < u32::try_from(n_cols).unwrap_or(0) {
                    let side = if c % 2 == 0 {
                        domain::Side::Lower
                    } else {
                        domain::Side::Upper
                    };
                    let val = if c % 5 == 0 { 1 } else { 4 };
                    if ws.tighten_bound(c, side, val, record::Fixing::Probed, None)
                        == working::BoundUpdate::Updated
                    {
                        changed.push(c);
                    }
                }
            }
            // Also append a synthetic binary equivalence row to test new-row extension.
            if n_cols >= 11 {
                ws.push_linear_row(working::WorkingRow {
                    terms: vec![(5, -1), (10, 1)],
                    lower: Some(0),
                    upper: Some(0),
                    live: true,
                    guard: working::Guard::Open,
                    origin: problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                    orig_id: None,
                    shadow_of_indicator: None,
                });
            }

            let inc_before = clk_inc.spent_sub_ticks();
            eng_inc.refresh_changed_cols(&ws, &changed, &mut clk_inc);
            let inc_spent = clk_inc.spent_sub_ticks().saturating_sub(inc_before);

            let full_before = clk_full.spent_sub_ticks();
            eng_full.refresh_base(&ws, &mut clk_full);
            let full_spent = clk_full.spent_sub_ticks().saturating_sub(full_before);

            assert_eq!(
                eng_inc.base_row_spans, eng_full.base_row_spans,
                "incremental base spans must match full refresh_base for ({n_rows}x{n_cols})"
            );
            assert!(
                inc_spent <= full_spent,
                "incremental refresh ({inc_spent}) should not exceed full refresh ({full_spent}) for ({n_rows}x{n_cols})"
            );

            // Probe parity on remaining unfixed binary columns.
            for probe_col in (0..u32::try_from(n_cols).unwrap_or(0)).step_by(5) {
                if !ws.is_binary(probe_col) {
                    continue;
                }
                for val in [0_i64, 1_i64] {
                    let out_inc =
                        eng_inc.probe_branch(&ws, &imp, probe_col, val, None, &mut clk_inc);
                    let out_full =
                        eng_full.probe_branch(&ws, &imp, probe_col, val, None, &mut clk_full);
                    assert_eq!(
                        format!("{out_inc:?}"),
                        format!("{out_full:?}"),
                        "probe outcome mismatch on col {probe_col}={val} ({n_rows}x{n_cols})"
                    );
                }
            }
        }
    }

    #[test]
    fn refresh_changed_cols_charges_degree_proportional_scan_work() {
        // One low-degree column among 500 disjoint rows: incremental refresh must stay O(deg),
        // not O(nnz).
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let y = b.add_binary().expect("y");
        let x = b.add_integer(0, 10).expect("x");
        b.add_linear(
            [(y, 1_i64), (x, 1_i64)],
            problem::scalar::LinearRange::le(10_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("low_deg");
        let mut obj = vec![(y, 1_i64)];
        for _ in 0..500 {
            let a = b.add_integer(0, 10).expect("a");
            let c = b.add_integer(0, 10).expect("c");
            let d = b.add_integer(0, 10).expect("d");
            let e = b.add_integer(0, 10).expect("e");
            b.add_linear(
                [(a, 1_i64), (c, 2_i64), (d, 3_i64), (e, 4_i64)],
                problem::scalar::LinearRange::le(50_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("bg");
            obj.push((a, 1_i64));
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut eng_inc = super::SparseBranchEngine::new(&ws, &mut clk);
        let mut eng_full = super::SparseBranchEngine::new(&ws, &mut clk);

        let y_slot = u32::try_from(y.slot()).expect("y_slot");
        assert_eq!(
            ws.fix_column(y_slot, 1, record::Fixing::Probed, None),
            working::BoundUpdate::Updated
        );

        let inc_before = clk.spent_sub_ticks();
        eng_inc.refresh_changed_cols(&ws, &[y_slot], &mut clk);
        let inc_wu = clock::DetClock::sub_ticks_to_work_units(
            clk.spent_sub_ticks().saturating_sub(inc_before),
        );

        let full_before = clk.spent_sub_ticks();
        eng_full.refresh_base(&ws, &mut clk);
        let full_wu = clock::DetClock::sub_ticks_to_work_units(
            clk.spent_sub_ticks().saturating_sub(full_before),
        );

        assert_eq!(eng_inc.base_row_spans, eng_full.base_row_spans);
        assert!(
            inc_wu <= 2 && full_wu >= 100,
            "expected O(deg) inc_wu ({inc_wu}) << O(nnz) full_wu ({full_wu})"
        );
    }

    #[test]
    fn refresh_incremental_matches_refresh_base_with_affine_substitution() {
        let mut b = problem::builder::Builder::new();
        let tag = problem::constraint::Tag::new(0);
        let y = b.add_binary().expect("y");
        let x = b.add_integer(0, 10).expect("x");
        let z = b.add_integer(0, 10).expect("z");
        b.add_linear(
            [(y, 1_i64), (x, 2_i64), (z, 1_i64)],
            problem::scalar::LinearRange::le(18_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("r0");
        b.add_linear(
            [(x, 1_i64), (z, -1_i64)],
            problem::scalar::LinearRange::ge(-4_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("r1");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(y, 1_i64), (x, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut eng_inc = super::SparseBranchEngine::new(&ws, &mut clk);
        let mut eng_full = super::SparseBranchEngine::new(&ws, &mut clk);

        let y_slot = u32::try_from(y.slot()).expect("y_slot");
        let x_slot = u32::try_from(x.slot()).expect("x_slot");
        let z_slot = u32::try_from(z.slot()).expect("z_slot");

        assert_eq!(
            ws.tighten_bound(z_slot, domain::Side::Upper, 6, record::Fixing::Probed, None),
            working::BoundUpdate::Updated
        );
        assert_eq!(
            ws.tighten_bound(x_slot, domain::Side::Lower, 2, record::Fixing::Probed, None),
            working::BoundUpdate::Updated
        );
        assert_eq!(
            ws.tighten_bound(x_slot, domain::Side::Upper, 5, record::Fixing::Probed, None),
            working::BoundUpdate::Updated
        );
        assert!(ws.substitute_affine_column_with_objectives(
            x_slot,
            y_slot,
            2,
            3,
            working::OpenGuardPolicy::EnforceOpen,
            &mut clk,
        ));

        eng_inc.refresh_incremental(&ws, &[z_slot, x_slot], &[x_slot], &mut clk);
        eng_full.refresh_base(&ws, &mut clk);

        assert_eq!(eng_inc.base_row_spans, eng_full.base_row_spans);
    }
}
