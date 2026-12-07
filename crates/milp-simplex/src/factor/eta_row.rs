//! Lazy row-to-eta transpose index and active-eta bitset workspace for row etas.

use crate::index::Key as _;
use crate::{engine, slot};

// Singly-linked node in the lazy row-eta transpose index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EtaLink {
    pub(super) eta: u32,
    pub(super) next: u32,
}

pub(super) const LINK_NONE: u32 = u32::MAX;

// Lazy row-to-eta transpose index and reusable bitset workspace for `ftran_row` and `btran_row`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct RowIndex {
    pub(super) row_head: Vec<u32>,
    pub(super) row_links: Vec<EtaLink>,
    pub(super) pivot_head: Vec<u32>,
    pub(super) pivot_links: Vec<EtaLink>,
    dirty_rows: Vec<slot::Row>,
    dirty_pivots: Vec<slot::Row>,
    indexed_etas: usize,
    pub(super) active_words: Vec<u64>,
}

impl RowIndex {
    pub(super) fn clear(&mut self) {
        for row in self.dirty_rows.drain(..) {
            if let Some(head) = self.row_head.get_mut(row.slot()) {
                *head = LINK_NONE;
            }
        }
        for row in self.dirty_pivots.drain(..) {
            if let Some(head) = self.pivot_head.get_mut(row.slot()) {
                *head = LINK_NONE;
            }
        }
        self.row_links.clear();
        self.pivot_links.clear();
        self.indexed_etas = 0;
    }

    pub(super) fn sync(
        &mut self,
        rows_len: usize,
        pivot: &[slot::Row],
        start: &[u32],
        index: &[slot::Row],
        missing: engine::InvariantError,
    ) -> Result<(), engine::InvariantError> {
        if self.row_head.len() < rows_len {
            self.row_head.resize(rows_len, LINK_NONE);
        }
        if self.pivot_head.len() < rows_len {
            self.pivot_head.resize(rows_len, LINK_NONE);
        }
        let target = pivot.len();
        while self.indexed_etas < target {
            let k = self.indexed_etas;
            let k_u32 = u32::try_from(k).map_err(|_| missing)?;
            let pivot_row = *pivot.get(k).ok_or(missing)?;
            let pivot_head = self.pivot_head.get_mut(pivot_row.slot()).ok_or(missing)?;
            let old_pivot_head = *pivot_head;
            if old_pivot_head == LINK_NONE {
                self.dirty_pivots.push(pivot_row);
            }
            let new_pivot_idx = u32::try_from(self.pivot_links.len()).map_err(|_| missing)?;
            if new_pivot_idx == LINK_NONE {
                return Err(missing);
            }
            self.pivot_links.push(EtaLink {
                eta: k_u32,
                next: old_pivot_head,
            });
            *pivot_head = new_pivot_idx;

            let begin = usize::try_from(*start.get(k).ok_or(missing)?).map_err(|_| missing)?;
            let end = usize::try_from(*start.get(k + 1).ok_or(missing)?).map_err(|_| missing)?;
            for &row in index.get(begin..end).ok_or(missing)? {
                let row_head = self.row_head.get_mut(row.slot()).ok_or(missing)?;
                let old_row_head = *row_head;
                if old_row_head == LINK_NONE {
                    self.dirty_rows.push(row);
                }
                let new_row_idx = u32::try_from(self.row_links.len()).map_err(|_| missing)?;
                if new_row_idx == LINK_NONE {
                    return Err(missing);
                }
                self.row_links.push(EtaLink {
                    eta: k_u32,
                    next: old_row_head,
                });
                *row_head = new_row_idx;
            }
            self.indexed_etas += 1;
        }
        Ok(())
    }
}
