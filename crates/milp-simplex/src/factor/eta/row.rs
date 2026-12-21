//! Row-eta solves and lazy row-to-eta transpose index.

use super::Etas;
use crate::index::Key as _;
use crate::sparse::scattered;
use crate::{session, slot};

impl Etas {
    fn sync_row_index(
        &mut self,
        rows_len: usize,
        missing: session::InvariantError,
    ) -> Result<(), session::InvariantError> {
        self.row_index
            .sync(rows_len, &self.pivot, &self.start, &self.index, missing)
    }

    // Row etas in creation order: x_pivot −= r_kᵀx.
    pub(crate) fn ftran_row(
        &mut self,
        x: &mut scattered::Scattered<slot::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, session::InvariantError> {
        if self.pivot.is_empty() {
            return Ok(0);
        }
        let missing = session::InvariantError {
            at: "eta::ftran_row",
        };
        let mut touched: u64 = 0;

        match mode {
            scattered::Mode::Sparse
                if x.tracking() != scattered::Index::Lost && x.count() < self.index.len() =>
            {
                if x.count() == 0 {
                    return Ok(0);
                }
                self.sync_row_index(x.values().len(), missing)?;
                let words = self.pivot.len().div_ceil(64);
                self.row_index.active_words.resize(words, 0);
                self.row_index.active_words.fill(0);
                let row_head = &self.row_index.row_head;
                let row_links = &self.row_index.row_links;
                let active_words = &mut self.row_index.active_words;
                for &row in x.keys_slice() {
                    let mut link_idx = row_head.get(row.slot()).copied().unwrap_or(LINK_NONE);
                    while link_idx != LINK_NONE {
                        let link = *row_links.get(link_idx as usize).ok_or(missing)?;
                        let w = (link.eta as usize) >> 6;
                        if let Some(word) = active_words.get_mut(w) {
                            *word |= 1_u64 << (link.eta & 63);
                        }
                        link_idx = link.next;
                    }
                }
                let (x_values, x_member, x_index) = x.sparse_parts_mut();
                for word_idx in 0..words {
                    let word_base = word_idx << 6;
                    loop {
                        let bits = active_words.get(word_idx).copied().unwrap_or(0);
                        if bits == 0 {
                            break;
                        }
                        let bit_idx = bits.trailing_zeros();
                        if let Some(slot) = active_words.get_mut(word_idx) {
                            *slot = bits & (bits - 1);
                        }
                        let k = word_base + usize::try_from(bit_idx).map_err(|_| missing)?;
                        let pivot = *self.pivot.get(k).ok_or(missing)?;
                        let begin = usize::try_from(*self.start.get(k).ok_or(missing)?)
                            .map_err(|_| missing)?;
                        let end = usize::try_from(*self.start.get(k + 1).ok_or(missing)?)
                            .map_err(|_| missing)?;
                        let rows = self.index.get(begin..end).ok_or(missing)?;
                        let multipliers = self.value.get(begin..end).ok_or(missing)?;
                        let mut sum = 0.0;
                        for (&row, &multiplier) in rows.iter().zip(multipliers) {
                            if let Some(&v) = x_values.get(row.slot()) {
                                sum += multiplier * v;
                            }
                        }
                        touched += 1 + u64::try_from(rows.len()).unwrap_or(u64::MAX);

                        if sum != 0.0 {
                            let pivot_slot = pivot.slot();
                            let inserted =
                                x_member.insert(u32::try_from(pivot_slot).unwrap_or(u32::MAX));
                            if inserted {
                                x_index.push(pivot);
                            }
                            *x_values.get_mut(pivot_slot).ok_or(missing)? += -sum;
                            if inserted {
                                let k_u32 = u32::try_from(k).unwrap_or(u32::MAX);
                                let mut link_idx =
                                    row_head.get(pivot_slot).copied().unwrap_or(LINK_NONE);
                                while link_idx != LINK_NONE {
                                    let link = *row_links.get(link_idx as usize).ok_or(missing)?;
                                    if link.eta <= k_u32 {
                                        break;
                                    }
                                    let w = (link.eta as usize) >> 6;
                                    if let Some(word) = active_words.get_mut(w) {
                                        *word |= 1_u64 << (link.eta & 63);
                                    }
                                    link_idx = link.next;
                                }
                            }
                        }
                    }
                }
            }
            scattered::Mode::Sparse => {
                let (x_values, x_member, x_index) = x.sparse_parts_mut();
                for (&pivot, span) in self.pivot.iter().zip(self.start.windows(2)) {
                    let &[begin, end] = span else {
                        return Err(missing);
                    };
                    let (begin, end) = (begin as usize, end as usize);
                    let rows = self.index.get(begin..end).ok_or(missing)?;
                    let multipliers = self.value.get(begin..end).ok_or(missing)?;
                    let mut sum = 0.0;
                    for (&row, &multiplier) in rows.iter().zip(multipliers) {
                        if let Some(&v) = x_values.get(row.slot()) {
                            sum += multiplier * v;
                        }
                    }
                    touched += 1 + rows.len() as u64;

                    if sum != 0.0 {
                        let pivot_slot = pivot.slot();
                        if x_member.insert(u32::try_from(pivot_slot).unwrap_or(u32::MAX)) {
                            x_index.push(pivot);
                        }
                        *x_values.get_mut(pivot_slot).ok_or(missing)? += -sum;
                    }
                }
            }
            scattered::Mode::Dense => {
                let mut wrote = false;
                let values = x.values_mut();
                for (&pivot, span) in self.pivot.iter().zip(self.start.windows(2)) {
                    let &[begin, end] = span else {
                        return Err(missing);
                    };
                    let (begin, end) = (begin as usize, end as usize);
                    let rows = self.index.get(begin..end).ok_or(missing)?;
                    let multipliers = self.value.get(begin..end).ok_or(missing)?;
                    let mut sum = 0.0;
                    for (&row, &multiplier) in rows.iter().zip(multipliers) {
                        if let Some(&v) = values.get(row.slot()) {
                            sum += multiplier * v;
                        }
                    }
                    touched += 1 + rows.len() as u64;
                    if sum != 0.0 {
                        *values.get_mut(pivot.slot()).ok_or(missing)? += -sum;
                        wrote = true;
                    }
                }
                if wrote {
                    x.set_lost();
                }
            }
        }
        Ok(touched)
    }

    // Row etas transposed, newest first: x_k −= r_k · x_pivot.
    pub(crate) fn btran_row(
        &mut self,
        x: &mut scattered::Scattered<slot::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, session::InvariantError> {
        if self.pivot.is_empty() {
            return Ok(0);
        }
        let missing = session::InvariantError {
            at: "eta::btran_row",
        };
        let mut touched: u64 = 0;

        match mode {
            scattered::Mode::Sparse | scattered::Mode::Dense
                if x.tracking() != scattered::Index::Lost
                    && x.count() < self.pivot.len()
                    && (mode == scattered::Mode::Sparse
                        || x.count().saturating_mul(8) < x.values().len()) =>
            {
                if x.count() == 0 {
                    return Ok(0);
                }
                self.sync_row_index(x.values().len(), missing)?;
                let words = self.pivot.len().div_ceil(64);
                self.row_index.active_words.resize(words, 0);
                self.row_index.active_words.fill(0);
                let pivot_head = &self.row_index.pivot_head;
                let pivot_links = &self.row_index.pivot_links;
                let active_words = &mut self.row_index.active_words;
                for &row in x.keys_slice() {
                    let mut link_idx = pivot_head.get(row.slot()).copied().unwrap_or(LINK_NONE);
                    while link_idx != LINK_NONE {
                        let link = *pivot_links.get(link_idx as usize).ok_or(missing)?;
                        let w = (link.eta as usize) >> 6;
                        if let Some(word) = active_words.get_mut(w) {
                            *word |= 1_u64 << (link.eta & 63);
                        }
                        link_idx = link.next;
                    }
                }
                let (x_values, x_member, x_index) = x.sparse_parts_mut();
                for word_idx in (0..words).rev() {
                    let word_base = word_idx << 6;
                    loop {
                        let bits = active_words.get(word_idx).copied().unwrap_or(0);
                        if bits == 0 {
                            break;
                        }
                        let bit_idx = 63 - bits.leading_zeros();
                        if let Some(slot) = active_words.get_mut(word_idx) {
                            *slot = bits & !(1_u64 << bit_idx);
                        }
                        let k = word_base + usize::try_from(bit_idx).map_err(|_| missing)?;
                        let pivot = *self.pivot.get(k).ok_or(missing)?;
                        let value = *x_values.get(pivot.slot()).ok_or(missing)?;
                        touched += 1;
                        if value != 0.0 {
                            let begin = usize::try_from(*self.start.get(k).ok_or(missing)?)
                                .map_err(|_| missing)?;
                            let end = usize::try_from(*self.start.get(k + 1).ok_or(missing)?)
                                .map_err(|_| missing)?;
                            let rows = self.index.get(begin..end).ok_or(missing)?;
                            let multipliers = self.value.get(begin..end).ok_or(missing)?;
                            let neg_value = -value;
                            touched += rows.len() as u64;
                            let k_u32 = u32::try_from(k).unwrap_or(u32::MAX);
                            for (&row, &multiplier) in rows.iter().zip(multipliers) {
                                let row_slot = row.slot();
                                let inserted =
                                    x_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX));
                                if inserted {
                                    x_index.push(row);
                                    let mut link_idx =
                                        pivot_head.get(row_slot).copied().unwrap_or(LINK_NONE);
                                    while link_idx != LINK_NONE {
                                        let link =
                                            *pivot_links.get(link_idx as usize).ok_or(missing)?;
                                        if link.eta < k_u32 {
                                            let w = (link.eta as usize) >> 6;
                                            if let Some(word) = active_words.get_mut(w) {
                                                *word |= 1_u64 << (link.eta & 63);
                                            }
                                        }
                                        link_idx = link.next;
                                    }
                                }
                                if let Some(dst) = x_values.get_mut(row_slot) {
                                    *dst += multiplier * neg_value;
                                }
                            }
                        }
                    }
                }
            }
            scattered::Mode::Sparse => {
                let (x_values, x_member, x_index) = x.sparse_parts_mut();
                for (&pivot, span) in self.pivot.iter().zip(self.start.windows(2)).rev() {
                    let value = *x_values.get(pivot.slot()).ok_or(missing)?;
                    touched += 1;

                    if value != 0.0 {
                        let &[begin, end] = span else {
                            return Err(missing);
                        };
                        let begin = usize::try_from(begin).map_err(|_| missing)?;
                        let end = usize::try_from(end).map_err(|_| missing)?;
                        let rows = self.index.get(begin..end).ok_or(missing)?;
                        let multipliers = self.value.get(begin..end).ok_or(missing)?;
                        let neg_value = -value;
                        touched += rows.len() as u64;
                        for (&row, &multiplier) in rows.iter().zip(multipliers) {
                            let row_slot = row.slot();
                            if x_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX)) {
                                x_index.push(row);
                            }
                            if let Some(dst) = x_values.get_mut(row_slot) {
                                *dst += multiplier * neg_value;
                            }
                        }
                    }
                }
            }
            scattered::Mode::Dense => {
                let mut wrote = false;
                let values = x.values_mut();
                for (&pivot, span) in self.pivot.iter().zip(self.start.windows(2)).rev() {
                    let value = *values.get(pivot.slot()).ok_or(missing)?;
                    touched += 1;

                    if value != 0.0 {
                        let &[begin, end] = span else {
                            return Err(missing);
                        };
                        let begin = usize::try_from(begin).map_err(|_| missing)?;
                        let end = usize::try_from(end).map_err(|_| missing)?;
                        let rows = self.index.get(begin..end).ok_or(missing)?;
                        let multipliers = self.value.get(begin..end).ok_or(missing)?;
                        if !rows.is_empty() {
                            let neg_value = -value;
                            touched += rows.len() as u64;
                            for (&row, &multiplier) in rows.iter().zip(multipliers) {
                                *values.get_mut(row.slot()).ok_or(missing)? +=
                                    multiplier * neg_value;
                            }
                            wrote = true;
                        }
                    }
                }
                if wrote {
                    x.set_lost();
                }
            }
        }
        Ok(touched)
    }
}

// Singly-linked node in the lazy row-eta transpose index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EtaLink {
    eta: u32,
    next: u32,
}

const LINK_NONE: u32 = u32::MAX;

// Lazy row-to-eta transpose index and reusable bitset workspace for `ftran_row` and `btran_row`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct RowIndex {
    row_head: Vec<u32>,
    row_links: Vec<EtaLink>,
    pivot_head: Vec<u32>,
    pivot_links: Vec<EtaLink>,
    dirty_rows: Vec<slot::Row>,
    dirty_pivots: Vec<slot::Row>,
    indexed_etas: usize,
    active_words: Vec<u64>,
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

    fn sync(
        &mut self,
        rows_len: usize,
        pivot: &[slot::Row],
        start: &[u32],
        index: &[slot::Row],
        missing: session::InvariantError,
    ) -> Result<(), session::InvariantError> {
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
