//! Term-level edits of sorted linear rows.

use super as working;
use super::rows;

/// One changed coefficient of a linear row; `0` stands for an absent term.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TermEdit {
    pub(crate) slot: u32,
    pub(crate) old: i64,
    pub(crate) new: i64,
}

/// Bookkeeping of one [`working::Working::edit_row_terms`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EditOutcome {
    /// Terms shifted to keep the row sorted.
    pub(crate) moved: usize,
    /// Zero coefficients left behind.
    pub(crate) holes: usize,
}

impl working::Working {
    /// Sets the coefficients in `edits` on strictly sorted row `r_idx`, keeping it strictly sorted
    /// and `row_inc` covering.
    ///
    /// Zeroed terms stay as zero coefficients until [`Self::drop_zero_terms`], except that a new
    /// column takes the place of one, so only the terms between the two positions move.
    pub(crate) fn edit_row_terms(&mut self, r_idx: usize, edits: &[TermEdit]) -> EditOutcome {
        let mut outcome = EditOutcome::default();
        let Some(row) = self.form.rows.get_mut(r_idx) else {
            return outcome;
        };
        let terms = &mut row.terms;
        let old_len = terms.len();
        let mut holes: Vec<u32> = Vec::new();
        let mut fresh: Vec<TermEdit> = Vec::new();
        for &edit in edits {
            match terms.binary_search_by_key(&edit.slot, |&(s, _)| s) {
                Ok(at) => {
                    if let Some(term) = terms.get_mut(at) {
                        term.1 = edit.new;
                    }
                    if edit.new == 0 {
                        holes.push(edit.slot);
                    }
                }
                Err(_) if edit.new != 0 => fresh.push(edit),
                Err(_) => {}
            }
        }
        for edit in &fresh {
            let at = terms.partition_point(|&(s, _)| s < edit.slot);
            let hole = holes
                .pop()
                .and_then(|slot| terms.binary_search_by_key(&slot, |&(s, _)| s).ok());
            let Some(hole) = hole else {
                outcome.moved = outcome.moved.saturating_add(terms.len().saturating_sub(at));
                terms.insert(at, (edit.slot, edit.new));
                continue;
            };
            let (span, target) = if hole < at {
                let span = terms.get_mut(hole..at);
                (span.map(|s| (s, true)), at.saturating_sub(1))
            } else {
                let span = terms.get_mut(at..=hole);
                (span.map(|s| (s, false)), at)
            };
            if let Some((span, left)) = span {
                outcome.moved = outcome.moved.saturating_add(span.len());
                if left {
                    span.rotate_left(1);
                } else {
                    span.rotate_right(1);
                }
            }
            if let Some(term) = terms.get_mut(target) {
                *term = (edit.slot, edit.new);
            }
        }
        outcome.holes = holes.len();
        if row.live {
            self.form.live_nnz = self
                .form
                .live_nnz
                .saturating_add(terms.len().saturating_sub(old_len));
        }
        for edit in &fresh {
            rows::insert_row_inc(&mut self.inc.row_inc, edit.slot, r_idx);
        }
        self.mark_row_dirty(r_idx);

        outcome
    }

    /// Removes zero coefficients from row `r_idx`, returning the number of terms scanned.
    pub(crate) fn drop_zero_terms(&mut self, r_idx: usize) -> usize {
        let Some(row) = self.form.rows.get_mut(r_idx) else {
            return 0;
        };
        let old_len = row.terms.len();
        row.terms.retain(|&(_, c)| c != 0);
        if row.live {
            self.form.live_nnz = self
                .form
                .live_nnz
                .saturating_sub(old_len.saturating_sub(row.terms.len()));
        }

        old_len
    }
}
