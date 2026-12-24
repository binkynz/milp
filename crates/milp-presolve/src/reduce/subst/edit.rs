//! In-place row edits for equality substitution.
//!
//! A substitution changes a row only at the pivot and at the formula's columns. Rebuilding a row
//! costs its length, which adds up when many pivots share a few very long rows; an edit costs a
//! binary search per changed term. Zeroed terms stay behind as holes until
//! [`RowEdits::compact`] drops them.

use milp_core::{clock, domain, util};

use crate::working;

/// What one substitution sweep knows about a row.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RowState {
    /// Order not verified yet.
    Unchecked,
    /// Out of order, with repeated columns or with zeros of its own, so always rebuilt.
    Unsorted,
    /// Strictly sorted by column.
    Sorted,
    /// Strictly sorted by column, with zero coefficients.
    Holed,
}

/// Rewritten row and, when it was edited in place, its changed coefficients.
pub(crate) struct RowRewrite {
    pub(crate) row: usize,
    pub(crate) edits: Option<Vec<working::edit::TermEdit>>,
}

/// Effect of a substitution on one row holding the pivot.
pub(super) enum EditPlan {
    /// Building the new row is cheaper, or an edit does not apply.
    Rebuild,
    /// These coefficients change; none leaves the coefficient range.
    Edit(Vec<working::edit::TermEdit>),
    /// A new coefficient leaves the coefficient range.
    OutOfRange,
}

/// Row knowledge and rewrite log of one substitution sweep.
pub(crate) struct RowEdits {
    /// One state per row, or empty when every row is rebuilt.
    states: Vec<RowState>,
    holed: Vec<usize>,
    /// One-based index into `pending` per row (`0` = no deferred insertions).
    pending_slot: Vec<usize>,
    /// Sorted deferred fresh insertions per row, disjoint from `row.terms`.
    pending: Vec<Vec<(u32, i64)>>,
    /// Rows rewritten since the log was last cleared, the pivot row last.
    pub(crate) rewrites: Vec<RowRewrite>,
}

const MAX_PENDING_PER_ROW: usize = 512;

impl RowEdits {
    /// Rebuilds every row, leaving no holes to compact.
    pub(crate) const fn rebuilding() -> Self {
        Self {
            states: Vec::new(),
            holed: Vec::new(),
            pending_slot: Vec::new(),
            pending: Vec::new(),
            rewrites: Vec::new(),
        }
    }

    /// Edits rows in place where that is cheaper; the caller must finish with [`Self::compact`].
    pub(crate) fn in_place(num_rows: usize) -> Self {
        Self {
            states: vec![RowState::Unchecked; num_rows],
            pending_slot: vec![0; num_rows],
            ..Self::rebuilding()
        }
    }

    /// Deferred sorted insertions awaiting compaction on row `r_idx`.
    pub(crate) fn pending_of(&self, r_idx: usize) -> &[(u32, i64)] {
        let Some(at) = self
            .pending_slot
            .get(r_idx)
            .copied()
            .and_then(|v| v.checked_sub(1))
        else {
            return &[];
        };
        self.pending.get(at).map_or(&[], Vec::as_slice)
    }

    /// Coefficient of `slot` in sorted row `r_idx`, checking both `terms` and deferred insertions.
    pub(crate) fn coeff(&self, r_idx: usize, terms: &[(u32, i64)], slot: u32) -> i64 {
        if let Ok(at) = terms.binary_search_by_key(&slot, |&(s, _)| s) {
            return terms.get(at).map_or(0, |&(_, c)| c);
        }
        let pending = self.pending_of(r_idx);
        if pending.is_empty() {
            return 0;
        }
        pending
            .binary_search_by_key(&slot, |&(s, _)| s)
            .ok()
            .and_then(|at| pending.get(at).map(|&(_, c)| c))
            .unwrap_or(0)
    }

    /// Ensures row `r_idx` owns a pending buffer and returns a mutable reference to it.
    fn pending_mut(&mut self, r_idx: usize) -> Option<&mut Vec<(u32, i64)>> {
        if r_idx >= self.pending_slot.len() {
            return None;
        }
        let slot = self.pending_slot.get_mut(r_idx)?;
        if *slot == 0 {
            self.pending.push(Vec::new());
            *slot = self.pending.len();
        }
        let idx = slot.checked_sub(1)?;
        self.pending.get_mut(idx)
    }

    /// Takes ownership of row `r_idx`'s deferred insertions, leaving its buffer empty.
    fn take_pending(&mut self, r_idx: usize) -> Vec<(u32, i64)> {
        let Some(at) = self
            .pending_slot
            .get(r_idx)
            .copied()
            .and_then(|v| v.checked_sub(1))
        else {
            return Vec::new();
        };
        self.pending
            .get_mut(at)
            .map_or_else(Vec::new, std::mem::take)
    }

    /// Whether to substitute a formula of `formula_len` terms into row `r_idx` by binary search:
    /// the row is strictly sorted and one search per changed term beats a scan.
    pub(super) fn is_searchable(
        &mut self,
        r_idx: usize,
        terms: &[(u32, i64)],
        formula_len: usize,
        clock: &mut clock::DetClock,
    ) -> bool {
        let Some(state) = self.states.get_mut(r_idx) else {
            return false;
        };
        if search_cost(terms.len(), formula_len) >= terms.len().saturating_add(formula_len) {
            return false;
        }
        if *state == RowState::Unchecked {
            record_eighths(clock, terms.len());
            *state = if terms.is_sorted_by(|a, b| a.0 < b.0) && terms.iter().all(|t| t.1 != 0) {
                RowState::Sorted
            } else {
                RowState::Unsorted
            };
        }
        *state != RowState::Unsorted
    }

    /// Plans `terms - a_pivot * x_pivot + scale * formula` for a searchable row, seeing
    /// any deferred insertions on `r_idx`.
    pub(super) fn plan_for_row(
        &self,
        r_idx: usize,
        terms: &[(u32, i64)],
        (pivot, a_pivot): (u32, i64),
        formula_terms: &[(u32, i64)],
        scale: i128,
    ) -> EditPlan {
        let pending = self.pending_of(r_idx);
        let rebuild_cost = terms
            .len()
            .saturating_add(pending.len())
            .saturating_add(formula_terms.len());
        if !formula_terms.is_sorted_by(|a, b| a.0 < b.0) {
            return EditPlan::Rebuild;
        }
        let mut edits = Vec::with_capacity(formula_terms.len().saturating_add(1));
        edits.push(working::edit::TermEdit {
            slot: pivot,
            old: a_pivot,
            new: 0,
        });
        // Deferred fresh insertions land in the small sorted `pending` buffer, not `terms`.
        let pending_cost = search_steps(pending.len()).saturating_add(pending.len() / 2);
        let mut cost = search_cost(terms.len(), formula_terms.len());
        for &(slot, coeff) in formula_terms {
            let old = if let Ok(at) = terms.binary_search_by_key(&slot, |&(s, _)| s) {
                terms.get(at).map_or(0, |&(_, c)| c)
            } else if let Ok(at) = pending.binary_search_by_key(&slot, |&(s, _)| s) {
                cost = cost.saturating_add(search_steps(pending.len()));
                pending.get(at).map_or(0, |&(_, c)| c)
            } else {
                cost = cost.saturating_add(pending_cost);
                0
            };
            let Some(new) = i128::from(coeff)
                .checked_mul(scale)
                .and_then(|add| add.checked_add(i128::from(old)))
                .filter(|&sum| sum == 0 || domain::Coefficient::admits(sum))
                .and_then(|sum| i64::try_from(sum).ok())
            else {
                return EditPlan::OutOfRange;
            };
            if new != old {
                edits.push(working::edit::TermEdit { slot, old, new });
            }
        }
        if cost >= rebuild_cost {
            return EditPlan::Rebuild;
        }

        EditPlan::Edit(edits)
    }

    /// Applies planned `edits` to row `r_idx`, deferring fresh insertions, and logs the rewrite.
    pub(super) fn apply(
        &mut self,
        ws: &mut working::Working,
        r_idx: usize,
        edits: Vec<working::edit::TermEdit>,
        clock: &mut clock::DetClock,
    ) {
        let mut scratch = self.take_pending(r_idx);
        let outcome = ws.edit_row_terms_deferred(r_idx, &edits, &mut scratch);
        let pending_len = scratch.len();
        if pending_len > 0 {
            if let Some(buf) = self.pending_mut(r_idx) {
                *buf = scratch;
            } else {
                // Defensive fallback so buffered terms are never dropped if metadata drifts.
                ws.merge_row_pending(r_idx, &scratch);
            }
        }
        record_eighths(clock, outcome.moved);
        let dirty = outcome.holes > 0 || pending_len > 0;
        if dirty
            && let Some(state) = self.states.get_mut(r_idx)
            && *state != RowState::Holed
        {
            *state = RowState::Holed;
            self.holed.push(r_idx);
        }
        self.rewrites.push(RowRewrite {
            row: r_idx,
            edits: Some(edits),
        });
        let terms_len = ws.form.rows.get(r_idx).map_or(0, |r| r.terms.len());
        if pending_len >= MAX_PENDING_PER_ROW
            || (pending_len > 0 && pending_len.saturating_mul(8) >= terms_len)
        {
            self.compact_row(ws, r_idx, clock);
        }
    }

    /// Clears deferred insertions before a rebuild (updating `live_nnz`) and marks `r_idx`
    /// unchecked.
    pub(super) fn log_rebuilt(&mut self, ws: &mut working::Working, r_idx: usize) {
        let dropped = self.take_pending(r_idx).len();
        if dropped > 0 {
            ws.uncount_live_pending(r_idx, dropped);
        }
        if let Some(state) = self.states.get_mut(r_idx) {
            *state = RowState::Unchecked;
        }
        self.log_changed(r_idx);
    }

    /// Logs a row that was retired or lost terms in some other way.
    pub(crate) fn log_changed(&mut self, r_idx: usize) {
        self.rewrites.push(RowRewrite {
            row: r_idx,
            edits: None,
        });
    }

    /// Drops holes and merges any deferred insertions into row `r_idx`.
    pub(crate) fn compact_row(
        &mut self,
        ws: &mut working::Working,
        r_idx: usize,
        clock: &mut clock::DetClock,
    ) {
        let pending = self.take_pending(r_idx);
        if !pending.is_empty() {
            if let Some(state) = self.states.get_mut(r_idx) {
                *state = RowState::Sorted;
            }
            record_eighths(clock, ws.merge_row_pending(r_idx, &pending));
            return;
        }
        if let Some(state) = self.states.get_mut(r_idx)
            && *state == RowState::Holed
        {
            *state = RowState::Sorted;
            record_eighths(clock, ws.drop_zero_terms(r_idx));
        }
    }

    /// Drops every remaining hole and flushes every remaining deferred insertion buffer.
    pub(crate) fn compact(&mut self, ws: &mut working::Working, clock: &mut clock::DetClock) {
        for r_idx in std::mem::take(&mut self.holed) {
            self.compact_row(ws, r_idx, clock);
        }
    }
}

/// Steps to look up the pivot and every formula term in a row of `len` terms.
fn search_cost(len: usize, formula_len: usize) -> usize {
    formula_len
        .saturating_add(1)
        .saturating_mul(search_steps(len))
}

/// Steps of a binary search over `len` sorted terms.
pub(super) fn search_steps(len: usize) -> usize {
    usize::try_from(usize::BITS.saturating_sub(len.leading_zeros())).unwrap_or(usize::MAX)
}

/// Charges `terms` visited terms at the substitution scan rate of eight per operation.
pub(super) fn record_eighths(clock: &mut clock::DetClock, terms: usize) {
    clock.record(
        clock::CounterFamily::Scan,
        util::sat_u64(terms.div_ceil(8).max(1)),
    );
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_core::{clock, domain, problem};

    use crate::{math, reduce, working};

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform())
    }

    fn workspace(cols: usize, rows: &[Vec<(usize, i64)>]) -> working::Working {
        let mut b = problem::builder::Builder::new();
        let ids: Vec<_> = (0..cols)
            .map(|i| {
                b.add_integer(-1, 1 + i64::try_from(i % 3).expect("small"))
                    .expect("col")
            })
            .collect();
        for (r_idx, row) in rows.iter().enumerate() {
            let terms = row
                .iter()
                .filter_map(|&(c, a)| ids.get(c).map(|&id| (id, a)))
                .collect::<Vec<_>>();
            let tag = problem::constraint::Tag::new(u32::try_from(r_idx).expect("row"));
            b.add_linear_domain(
                terms,
                domain::Range::AtMost(40),
                problem::constraint::Origin::Model(tag),
            )
            .expect("row");
        }
        b.objective(vec![]).expect("objective");
        working::Working::from_problem(&b.build().expect("problem"), None, &mut test_clock())
            .expect("workspace")
    }

    fn substitute(
        ws: &mut working::Working,
        pivot_row: usize,
        formula: &working::Formula,
        row_edits: &mut super::RowEdits,
        clk: &mut clock::DetClock,
    ) -> bool {
        reduce::subst::apply::apply_formula_substitution_tracking(
            ws,
            pivot_row,
            None,
            formula.clone(),
            reduce::subst::SubstitutionRecordKind::Equality,
            row_edits,
            clk,
        )
        .expect("no contradiction")
    }

    fn formula(column: u32, terms: &[(u32, i64)]) -> working::Formula {
        working::Formula {
            column,
            denom: 1,
            rhs: 1,
            terms: terms.to_vec(),
        }
    }

    /// Long row over the even columns below `2 * len`.
    fn long_row(len: usize) -> Vec<(usize, i64)> {
        (0..len).map(|i| (2 * i, 1)).collect()
    }

    #[test]
    fn new_column_takes_the_place_of_the_pivot_after_compaction() {
        for (new, expected) in [(1_u32, 1_usize), (255, 127)] {
            let mut ws = workspace(256, &[vec![(200, 1)], long_row(128)]);
            let mut row_edits = super::RowEdits::in_place(ws.form.rows.len());
            let nnz = ws.total_live_nnz();
            let f = formula(200, &[(new, 3)]);
            assert!(substitute(
                &mut ws,
                0,
                &f,
                &mut row_edits,
                &mut test_clock()
            ));

            let rewrite = row_edits.rewrites.first().expect("rewrite");
            assert!(rewrite.edits.is_some(), "edited in place");
            assert_eq!(row_edits.pending_of(1), &[(new, 3)]);
            assert_eq!(ws.total_live_nnz(), nnz);
            assert_eq!(
                row_edits.coeff(1, &ws.form.rows.get(1).expect("row").terms, new),
                3
            );
            assert_eq!(
                row_edits.coeff(1, &ws.form.rows.get(1).expect("row").terms, 200),
                0
            );
            row_edits.compact(&mut ws, &mut test_clock());
            let row = ws.form.rows.get(1).expect("row");
            assert_eq!(row.terms.len(), 128);
            assert!(row.terms.is_sorted_by(|a, b| a.0 < b.0));
            assert_eq!(row.terms.get(expected), Some(&(new, 3)));
            assert_eq!(
                ws.inc.row_inc.get(new as usize).map(Vec::as_slice),
                Some(&[1][..])
            );
            assert_eq!(ws.total_live_nnz(), nnz - 1);
        }
    }

    #[test]
    fn deferred_insertions_charge_sublinearly_and_handle_update_cancel_and_refill() {
        let len = 4_096;
        let mut pivots: Vec<Vec<(usize, i64)>> = (0..16).map(|i| vec![(2 * i, 1)]).collect();
        pivots.push(long_row(len));
        let target = pivots.len() - 1;
        let mut ws = workspace(2 * len + 16, &pivots);
        let mut row_edits = super::RowEdits::in_place(ws.form.rows.len());
        let mut clk = test_clock();
        let before = clk.spent_sub_ticks();
        let base_nnz = ws.total_live_nnz();

        for i in 0..16_u32 {
            let new_col = u32::try_from(2 * len).expect("new") - 1 - 2 * i;
            let f = formula(2 * i, &[(new_col, 2)]);
            assert!(substitute(
                &mut ws,
                i as usize,
                &f,
                &mut row_edits,
                &mut clk
            ));
        }
        // Update a pending term, cancel another pending term, and refill a zeroed hole.
        let p_update = u32::try_from(2 * len - 1).expect("u");
        let p_cancel = u32::try_from(2 * len - 3).expect("c");
        row_edits.apply(
            &mut ws,
            target,
            vec![
                crate::working::edit::TermEdit {
                    slot: p_update,
                    old: 2,
                    new: 5,
                },
                crate::working::edit::TermEdit {
                    slot: p_cancel,
                    old: 2,
                    new: 0,
                },
                crate::working::edit::TermEdit {
                    slot: 0,
                    old: 0,
                    new: 7,
                },
            ],
            &mut clk,
        );
        // 16 pivot rows retired (-16) plus 15 active pending insertions (+15).
        assert_eq!(ws.total_live_nnz(), base_nnz - 1);
        assert_eq!(
            row_edits.coeff(
                target,
                &ws.form.rows.get(target).expect("row").terms,
                p_update
            ),
            5
        );
        assert_eq!(
            row_edits.coeff(
                target,
                &ws.form.rows.get(target).expect("row").terms,
                p_cancel
            ),
            0
        );
        assert_eq!(
            row_edits.coeff(target, &ws.form.rows.get(target).expect("row").terms, 0),
            7
        );
        row_edits.compact(&mut ws, &mut clk);
        let row = ws.form.rows.get(target).expect("row");
        assert_eq!(row.terms.len(), len - 15 + 15);
        assert!(row.terms.is_sorted_by(|a, b| a.0 < b.0));
        assert!(row.terms.iter().all(|&(_, c)| c != 0));
        assert_eq!(ws.total_live_nnz(), base_nnz - 16);
        assert!(row_edits.pending_of(target).is_empty());

        let total = clk.spent_sub_ticks() - before;
        let mut eager = test_clock();
        super::record_eighths(&mut eager, 16 * len);
        assert!(
            total < eager.spent_sub_ticks(),
            "deferred batching must cost less than 16 full-row shifts ({total} vs {})",
            eager.spent_sub_ticks()
        );
    }

    #[test]
    fn stale_incidence_costs_a_search_not_a_scan() {
        let len = 4_096;
        let mut ws = workspace(2 * len, &[vec![(1, 1)], long_row(len)]);
        // Column 1 stays listed in row 1 after its coefficient cancelled.
        ws.inc.row_inc.get_mut(1).expect("column").push(1);
        let mut row_edits = super::RowEdits::in_place(ws.form.rows.len());
        let mut clk = test_clock();
        let terms = ws.form.rows.get(1).expect("row").terms.clone();
        assert!(row_edits.is_searchable(1, &terms, 1, &mut clk));

        let before = clk.spent_sub_ticks();
        let f = formula(1, &[(3, 1)]);
        assert!(substitute(&mut ws, 0, &f, &mut row_edits, &mut clk));
        let stale = clk.spent_sub_ticks() - before;
        let mut scan = test_clock();
        super::record_eighths(&mut scan, len);
        assert!(stale * 16 < scan.spent_sub_ticks(), "{stale}");
        assert_eq!(ws.form.rows.get(1).expect("row").terms, terms);
        assert!(row_edits.rewrites.iter().all(|rewrite| rewrite.row != 1));
    }

    #[test]
    fn retired_pivot_row_keeps_its_holes_until_compacted() {
        let mut ws = workspace(128, &[vec![(0, 1)], long_row(64)]);
        let mut row_edits = super::RowEdits::in_place(ws.form.rows.len());
        let mut clk = test_clock();
        let f = formula(4, &[]);
        assert!(substitute(&mut ws, 0, &f, &mut row_edits, &mut clk));
        let f = formula(6, &[]);
        assert!(substitute(&mut ws, 1, &f, &mut row_edits, &mut clk));
        row_edits.compact(&mut ws, &mut clk);
        let row = ws.form.rows.get(1).expect("row");
        assert!(!row.live);
        assert_eq!(row.terms.len(), 63);
        assert!(row.terms.iter().all(|&(_, a)| a != 0));
        assert_eq!(ws.total_live_nnz(), 0);
    }

    proptest! {
        /// Edited rows, once compacted, and their followed spans equal rebuilt ones.
        #[test]
        fn edits_match_rebuilds(
            rows in prop::collection::vec(
                prop::collection::btree_map(0..96_usize, -3..=3_i64, 1..96), 1..4),
            steps in prop::collection::vec(
                (0..96_u32, prop::collection::btree_map(0..96_u32, -2..=2_i64, 0..4)), 1..12),
        ) {
            // Row `i` below `steps.len()` stands in for the pivot row of step `i`.
            let mut all: Vec<Vec<(usize, i64)>> = steps.iter().map(|_| vec![(0, 1)]).collect();
            all.extend(rows.iter().map(|row| {
                row.iter().map(|(&c, &a)| (c, a)).filter(|t| t.1 != 0).collect()
            }));
            let mut edited = workspace(96, &all);
            let mut rebuilt = workspace(96, &all);
            let num_rows = edited.form.rows.len();
            let mut row_edits = super::RowEdits::in_place(num_rows);
            let mut plain = super::RowEdits::rebuilding();
            let mut spans = reduce::spans::SpanCache::new(num_rows);
            let mut clk = test_clock();
            for r_idx in 0..num_rows {
                spans.span(&edited, r_idx, &mut clk);
            }
            for (pivot_row, (column, terms)) in steps.iter().enumerate() {
                let terms: Vec<(u32, i64)> = terms
                    .iter()
                    .map(|(&c, &a)| (c, a))
                    .filter(|&(c, a)| c != *column && a != 0)
                    .collect();
                let f = formula(*column, &terms);
                row_edits.rewrites.clear();
                prop_assert_eq!(
                    substitute(&mut edited, pivot_row, &f, &mut row_edits, &mut clk),
                    substitute(&mut rebuilt, pivot_row, &f, &mut plain, &mut clk)
                );
                spans.follow(&edited, &row_edits.rewrites);
                for (r_idx, row) in rebuilt.form.rows.iter().enumerate() {
                    let fresh =
                        math::Span::over(&row.terms, &rebuilt.cols.boxes, &rebuilt.cols.opens);
                    prop_assert_eq!(spans.span(&edited, r_idx, &mut clk), fresh);
                }
            }
            row_edits.compact(&mut edited, &mut clk);
            for (a, b) in edited.form.rows.iter().zip(&rebuilt.form.rows) {
                prop_assert_eq!(&a.terms, &b.terms);
                prop_assert_eq!((a.lower, a.upper, a.live), (b.lower, b.upper, b.live));
            }
            prop_assert_eq!(edited.total_live_nnz(), rebuilt.total_live_nnz());
            prop_assert_eq!(&edited.inc.row_inc, &rebuilt.inc.row_inc);
        }
    }
}
