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

/// Bookkeeping of one [`working::Working::edit_row_terms_deferred`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EditOutcome {
    /// Terms shifted to keep the row sorted.
    pub(crate) moved: usize,
    /// Zero coefficients left behind.
    pub(crate) holes: usize,
}

impl working::Working {
    /// Sets the coefficients in `edits` on strictly sorted row `r_idx`, updating existing slots
    /// (including zero holes) in place and buffering brand-new columns in sorted `pending`.
    ///
    /// Keeps `row.terms` and `pending` strictly sorted and disjoint on all slots, while keeping
    /// `row_inc` covering and `live_nnz` exact.
    pub(crate) fn edit_row_terms_deferred(
        &mut self,
        r_idx: usize,
        edits: &[TermEdit],
        pending: &mut Vec<(u32, i64)>,
    ) -> EditOutcome {
        let mut outcome = EditOutcome::default();
        let Some(row) = self.form.rows.get_mut(r_idx) else {
            return outcome;
        };
        let terms = &mut row.terms;
        let old_pending = pending.len();
        let mut inserted_slots: Vec<u32> = Vec::new();
        for &edit in edits {
            if let Ok(at) = terms.binary_search_by_key(&edit.slot, |&(s, _)| s) {
                if let Some(term) = terms.get_mut(at) {
                    term.1 = edit.new;
                }
                if edit.new == 0 {
                    outcome.holes = outcome.holes.saturating_add(1);
                }
                continue;
            }
            match pending.binary_search_by_key(&edit.slot, |&(s, _)| s) {
                Ok(at) => {
                    if edit.new == 0 {
                        outcome.moved = outcome
                            .moved
                            .saturating_add(pending.len().saturating_sub(at));
                        pending.remove(at);
                    } else if let Some(term) = pending.get_mut(at) {
                        term.1 = edit.new;
                    }
                }
                Err(at) if edit.new != 0 => {
                    outcome.moved = outcome
                        .moved
                        .saturating_add(pending.len().saturating_sub(at));
                    pending.insert(at, (edit.slot, edit.new));
                    inserted_slots.push(edit.slot);
                }
                Err(_) => {}
            }
        }
        if row.live {
            if pending.len() >= old_pending {
                self.form.live_nnz = self
                    .form
                    .live_nnz
                    .saturating_add(pending.len().saturating_sub(old_pending));
            } else {
                self.form.live_nnz = self
                    .form
                    .live_nnz
                    .saturating_sub(old_pending.saturating_sub(pending.len()));
            }
        }
        for slot in inserted_slots {
            rows::insert_row_inc(&mut self.inc.row_inc, slot, r_idx);
        }
        self.mark_row_dirty(r_idx);

        outcome
    }

    /// Merges sorted non-zero `pending` terms into strictly sorted row `r_idx` while dropping
    /// zero coefficients, returning the total terms visited.
    ///
    /// Expects `pending` and `row.terms` to be disjoint on all slots and `live_nnz` to already
    /// include `pending.len()` when the row is live.
    pub(crate) fn merge_row_pending(&mut self, r_idx: usize, pending: &[(u32, i64)]) -> usize {
        let Some(row) = self.form.rows.get_mut(r_idx) else {
            return 0;
        };
        let old_terms = std::mem::take(&mut row.terms);
        let old_len = old_terms.len();
        let mut merged = Vec::with_capacity(old_len.saturating_add(pending.len()));
        let mut i = 0_usize;
        let mut j = 0_usize;
        let mut dropped_zeros = 0_usize;
        while i < old_len || j < pending.len() {
            match (old_terms.get(i), pending.get(j)) {
                (Some(&(rs, rc)), Some(&(ps, pc))) => {
                    if rs <= ps {
                        if rc == 0 {
                            dropped_zeros = dropped_zeros.saturating_add(1);
                        } else {
                            merged.push((rs, rc));
                        }
                        i = i.saturating_add(1);
                    } else {
                        if pc != 0 {
                            merged.push((ps, pc));
                        }
                        j = j.saturating_add(1);
                    }
                }
                (Some(&(rs, rc)), None) => {
                    if rc == 0 {
                        dropped_zeros = dropped_zeros.saturating_add(1);
                    } else {
                        merged.push((rs, rc));
                    }
                    i = i.saturating_add(1);
                }
                (None, Some(&(ps, pc))) => {
                    if pc != 0 {
                        merged.push((ps, pc));
                    }
                    j = j.saturating_add(1);
                }
                (None, None) => break,
            }
        }
        if row.live {
            self.form.live_nnz = self.form.live_nnz.saturating_sub(dropped_zeros);
        }
        row.terms = merged;

        old_len.saturating_add(pending.len())
    }

    /// Subtracts `count` from `live_nnz` when row `r_idx` is live (used before rebuilding a row
    /// whose deferred pending terms were already counted).
    pub(crate) fn uncount_live_pending(&mut self, r_idx: usize, count: usize) {
        if self.form.rows.get(r_idx).is_some_and(|r| r.live) {
            self.form.live_nnz = self.form.live_nnz.saturating_sub(count);
        }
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
