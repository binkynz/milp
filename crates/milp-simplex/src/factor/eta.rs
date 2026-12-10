//! Eta files for L and Forrest-Tomlin row etas.
//!
//! # References
//!
//! - J. J. H. Forrest, J. A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.
//! - Leena M. Suhl, Uwe H. Suhl (1993). A fast LU update for linear programming. Annals of Operations Research 43(1):33-47.

use crate::index::Key as _;
use crate::sparse::scattered;
use crate::{session, slot};

// A file of etas, each a pivot row and its entries: L's column etas from factorising, or the
// row etas the Forrest-Tomlin updates append. Every solve returns the entries and etas it
// visited.
#[derive(Debug)]
pub(crate) struct Etas {
    pivot: Vec<slot::Row>,
    start: Vec<u32>,
    index: Vec<slot::Row>,
    value: Vec<f64>,
    row_index: eta_row::RowIndex,
}

impl PartialEq for Etas {
    fn eq(&self, other: &Etas) -> bool {
        self.pivot == other.pivot
            && self.start == other.start
            && self.index == other.index
            && self.value == other.value
    }
}

type Entries<'a> = std::iter::Zip<std::slice::Iter<'a, slot::Row>, std::slice::Iter<'a, f64>>;

impl Etas {
    pub(crate) fn new() -> Etas {
        Etas {
            pivot: Vec::new(),
            start: vec![0],
            index: Vec::new(),
            value: Vec::new(),
            row_index: eta_row::RowIndex::default(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.pivot.clear();
        self.start.clear();
        self.start.push(0);
        self.index.clear();
        self.value.clear();
        self.row_index.clear();
    }

    pub(crate) fn nonzeros(&self) -> usize {
        self.index.len()
    }

    pub(crate) fn count(&self) -> u32 {
        u32::try_from(self.pivot.len()).unwrap_or(u32::MAX)
    }

    // Every eta, oldest first.
    pub(crate) fn all(&self) -> impl DoubleEndedIterator<Item = slot::Eta> + use<> {
        (0..self.count()).map(slot::Eta::from_slot)
    }

    pub(crate) fn push(&mut self, row: slot::Row, value: f64) {
        self.index.push(row);
        self.value.push(value);
    }

    pub(crate) fn finish(&mut self, pivot: slot::Row) -> Result<(), session::InvariantError> {
        let end = u32::try_from(self.index.len())
            .map_err(|_| session::InvariantError { at: "eta::finish" })?;

        if self.start.last().is_some_and(|&start| start < end) {
            self.pivot.push(pivot);
            self.start.push(end);
        }
        Ok(())
    }

    pub(crate) fn pivot(&self, eta: slot::Eta) -> Option<slot::Row> {
        self.pivot.get(eta.slot()).copied()
    }

    pub(crate) fn eta_rows(&self, eta: slot::Eta) -> Option<&[slot::Row]> {
        let begin = *self.start.get(eta.slot())? as usize;
        let end = *self.start.get(eta.slot() + 1)? as usize;

        self.index.get(begin..end)
    }

    pub(crate) fn eta_slices(&self, eta: slot::Eta) -> Option<(slot::Row, &[slot::Row], &[f64])> {
        let pivot = self.pivot(eta)?;
        let (rows, values) = self.eta_entries(eta)?;

        Some((pivot, rows, values))
    }

    fn eta_entries(&self, eta: slot::Eta) -> Option<(&[slot::Row], &[f64])> {
        let begin = *self.start.get(eta.slot())? as usize;
        let end = *self.start.get(eta.slot() + 1)? as usize;
        let rows = self.index.get(begin..end)?;
        let values = self.value.get(begin..end)?;

        Some((rows, values))
    }

    pub(crate) fn eta(&self, eta: slot::Eta) -> Option<(slot::Row, Entries<'_>)> {
        let (pivot, rows, values) = self.eta_slices(eta)?;

        Some((pivot, rows.iter().zip(values.iter())))
    }

    // Column etas in creation order: x_k −= l_k · x_pivot.
    pub(crate) fn ftran_column(
        &self,
        x: &mut scattered::Scattered<slot::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, session::InvariantError> {
        if self.pivot.is_empty() {
            return Ok(0);
        }
        let missing = session::InvariantError {
            at: "eta::ftran_column",
        };
        let mut touched: u64 = 0;

        match mode {
            scattered::Mode::Sparse => {
                let (x_values, x_member, x_index) = x.sparse_parts_mut();
                for (&pivot, span) in self.pivot.iter().zip(self.start.windows(2)) {
                    let value = *x_values.get(pivot.slot()).ok_or(missing)?;
                    touched += 1;
                    if value == 0.0 {
                        continue;
                    }
                    let &[begin, end] = span else {
                        return Err(missing);
                    };
                    let (begin, end) = (begin as usize, end as usize);
                    let rows = self.index.get(begin..end).ok_or(missing)?;
                    let multipliers = self.value.get(begin..end).ok_or(missing)?;
                    let neg_value = -value;
                    touched += rows.len() as u64;
                    for (&row, &multiplier) in rows.iter().zip(multipliers) {
                        let row_slot = row.slot();
                        if x_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX)) {
                            x_index.push(row);
                        }
                        *x_values.get_mut(row_slot).ok_or(missing)? += multiplier * neg_value;
                    }
                }
            }
            scattered::Mode::Dense => {
                let mut wrote = false;
                let values = x.values_mut();
                for (&pivot, span) in self.pivot.iter().zip(self.start.windows(2)) {
                    let value = *values.get(pivot.slot()).ok_or(missing)?;
                    touched += 1;
                    if value == 0.0 {
                        continue;
                    }
                    let &[begin, end] = span else {
                        return Err(missing);
                    };
                    let (begin, end) = (begin as usize, end as usize);
                    let rows = self.index.get(begin..end).ok_or(missing)?;
                    let multipliers = self.value.get(begin..end).ok_or(missing)?;
                    if !rows.is_empty() {
                        let neg_value = -value;
                        touched += rows.len() as u64;
                        for (&row, &multiplier) in rows.iter().zip(multipliers) {
                            if let Some(dst) = values.get_mut(row.slot()) {
                                *dst += multiplier * neg_value;
                            }
                        }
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

    pub(crate) fn ftran_column_at(
        &self,
        etas: impl Iterator<Item = slot::Eta>,
        x: &mut scattered::Scattered<slot::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: "eta::ftran_column",
        };
        let mut touched: u64 = 0;

        match mode {
            scattered::Mode::Sparse => {
                let (x_values, x_member, x_index) = x.sparse_parts_mut();
                for eta in etas {
                    let pivot = self.pivot(eta).ok_or(missing)?;
                    let value = *x_values.get(pivot.slot()).ok_or(missing)?;
                    touched += 1;
                    if value == 0.0 {
                        continue;
                    }

                    let (rows, multipliers) = self.eta_entries(eta).ok_or(missing)?;
                    let neg_value = -value;
                    touched += rows.len() as u64;
                    for (&row, &multiplier) in rows.iter().zip(multipliers) {
                        let row_slot = row.slot();
                        if x_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX)) {
                            x_index.push(row);
                        }
                        *x_values.get_mut(row_slot).ok_or(missing)? += multiplier * neg_value;
                    }
                }
            }
            scattered::Mode::Dense => {
                let mut wrote = false;
                let values = x.values_mut();
                for eta in etas {
                    let pivot = self.pivot(eta).ok_or(missing)?;
                    let value = *values.get(pivot.slot()).ok_or(missing)?;
                    touched += 1;
                    if value == 0.0 {
                        continue;
                    }

                    let (rows, multipliers) = self.eta_entries(eta).ok_or(missing)?;
                    if !rows.is_empty() {
                        let neg_value = -value;
                        touched += rows.len() as u64;
                        for (&row, &multiplier) in rows.iter().zip(multipliers) {
                            if let Some(dst) = values.get_mut(row.slot()) {
                                *dst += multiplier * neg_value;
                            }
                        }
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

    // Column etas transposed, newest first: x_pivot −= l_kᵀx.
    pub(crate) fn btran_column(
        &self,
        x: &mut scattered::Scattered<slot::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, session::InvariantError> {
        if self.pivot.is_empty() {
            return Ok(0);
        }
        let missing = session::InvariantError {
            at: "eta::btran_column",
        };
        let mut touched: u64 = 0;

        match mode {
            scattered::Mode::Sparse => {
                let (x_values, x_member, x_index) = x.sparse_parts_mut();
                for (&pivot, span) in self.pivot.iter().zip(self.start.windows(2)).rev() {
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
                for (&pivot, span) in self.pivot.iter().zip(self.start.windows(2)).rev() {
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

    pub(crate) fn btran_column_at(
        &self,
        etas: impl Iterator<Item = slot::Eta>,
        x: &mut scattered::Scattered<slot::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: "eta::btran_column",
        };
        let mut touched: u64 = 0;

        match mode {
            scattered::Mode::Sparse => {
                let (x_values, x_member, x_index) = x.sparse_parts_mut();
                for eta in etas {
                    let (pivot, rows, multipliers) = self.eta_slices(eta).ok_or(missing)?;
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
                for eta in etas {
                    let (pivot, rows, multipliers) = self.eta_slices(eta).ok_or(missing)?;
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
                    let mut link_idx = row_head
                        .get(row.slot())
                        .copied()
                        .unwrap_or(eta_row::LINK_NONE);
                    while link_idx != eta_row::LINK_NONE {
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
                                let mut link_idx = row_head
                                    .get(pivot_slot)
                                    .copied()
                                    .unwrap_or(eta_row::LINK_NONE);
                                while link_idx != eta_row::LINK_NONE {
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
            scattered::Mode::Sparse
                if x.tracking() != scattered::Index::Lost && x.count() < self.pivot.len() =>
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
                    let mut link_idx = pivot_head
                        .get(row.slot())
                        .copied()
                        .unwrap_or(eta_row::LINK_NONE);
                    while link_idx != eta_row::LINK_NONE {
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
                                    let mut link_idx = pivot_head
                                        .get(row_slot)
                                        .copied()
                                        .unwrap_or(eta_row::LINK_NONE);
                                    while link_idx != eta_row::LINK_NONE {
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

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Etas {
    fn clone(&self) -> Etas {
        Etas {
            pivot: self.pivot.clone(),
            start: self.start.clone(),
            index: self.index.clone(),
            value: self.value.clone(),
            row_index: eta_row::RowIndex::default(),
        }
    }

    fn clone_from(&mut self, source: &Etas) {
        self.pivot.clone_from(&source.pivot);
        self.start.clone_from(&source.start);
        self.index.clone_from(&source.index);
        self.value.clone_from(&source.value);
        self.row_index.clear();
    }
}

/// Lazy row-to-eta transpose index and active-eta bitset workspace for row etas.
mod eta_row {
    use crate::index::Key as _;
    use crate::{session, slot};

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
                let end =
                    usize::try_from(*start.get(k + 1).ok_or(missing)?).map_err(|_| missing)?;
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
}

/// L etas linked for hypersparse solves.
///
/// Links rebuilt with L, guarded forward and backward bitset walks (`Route::Walk`) and a reached-set ordering that keep every route bit-identical to a sweep.
///
/// # References
///
/// - J. A. J. Hall, K. I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and how to exploit it. Computational Optimization and Applications 32(3):259-283.
/// - John R. Gilbert, Tim Peierls (1988). Sparse partial pivoting in time proportional to arithmetic operations. SIAM Journal on Scientific and Statistical Computing 9(5):862-874.
pub(crate) mod lower {
    use crate::factor::route as reach;
    use crate::factor::{eta, route};
    use crate::index::{self, Key as _};
    use crate::sparse::scattered;
    use crate::{session, slot};

    // L as the column etas factorising produced, with the links that let a sparse right-hand side
    // find the etas it reaches and the search that follows them. The links always describe the etas:
    // only a rebuild writes either.
    #[derive(Debug, PartialEq)]
    pub(crate) struct Lower {
        rows: u32,
        etas: eta::Etas,
        links: Links,
        reach: reach::Reach,
    }

    impl Lower {
        pub(crate) fn new() -> Lower {
            Lower {
                rows: 0,
                etas: eta::Etas::new(),
                links: Links::new(),
                reach: reach::Reach::new(),
            }
        }

        pub(crate) fn nonzeros(&self) -> usize {
            self.etas.nonzeros()
        }

        // Empties L, lets `fill` write its etas, and links them. A fill that fails leaves L empty.
        pub(crate) fn rebuild<T>(
            &mut self,
            rows: u32,
            fill: impl FnOnce(&mut eta::Etas) -> Result<T, session::InvariantError>,
        ) -> Result<T, session::InvariantError> {
            self.etas.clear();
            let filled = fill(&mut self.etas);
            if filled.is_err() {
                self.etas.clear();
            }

            self.rows = rows;
            self.links.build(&self.etas, rows)?;
            self.reach.reset(rows);
            filled
        }

        pub(crate) fn clear(&mut self) -> Result<(), session::InvariantError> {
            self.etas.clear();
            self.rows = 0;
            self.links.build(&self.etas, 0)?;
            self.reach.reset(0);
            Ok(())
        }

        // The search starts afresh, as after `rebuild`.
        pub(crate) fn rewind(&mut self) {
            self.reach.rewind();
        }

        pub(crate) fn ftran(
            &mut self,
            x: &mut scattered::Scattered<slot::Row>,
            route: route::Route,
            queue: &mut reach::Queue,
        ) -> Result<u64, session::InvariantError> {
            match route {
                route::Route::Reach => {}
                route::Route::Walk if x.tracking() == scattered::Index::Exact => {
                    return self.ftran_walked(x, queue);
                }
                route::Route::Walk | route::Route::Sweep(_) => {
                    return self.etas.ftran_column(x, route.mode());
                }
            }

            let missing = session::InvariantError { at: "lower::ftran" };
            self.reach.start_explore();
            let mut searched: u64 = 0;
            for &row in x.keys_slice() {
                if self.reach.mark_row(row)? {
                    if let Some(eta) = self.links.pivoted(row) {
                        let slot = Lower::place(eta);
                        self.reach.push_bfs_slot(eta.slot());
                        self.reach.record_place(slot);
                    } else {
                        searched = searched.saturating_add(1);
                    }
                }
            }
            while let Some(eta_key) = self.reach.pop_row() {
                let eta = slot::Eta::from_slot(u32::try_from(eta_key.slot()).unwrap_or(u32::MAX));
                let rows = self.etas.eta_rows(eta).unwrap_or_default();
                searched = searched.saturating_add(1 + rows.len() as u64);
                for &succ in rows {
                    if self.reach.mark_row(succ)? {
                        if let Some(next_eta) = self.links.pivoted(succ) {
                            let slot = Lower::place(next_eta);
                            self.reach.push_bfs_slot(next_eta.slot());
                            self.reach.record_place(slot);
                        } else {
                            searched = searched.saturating_add(1);
                        }
                    }
                }
            }
            self.reach
                .sort(reach::Direction::Forward, self.etas.count())?;

            let reached = self.reach.places().map(slot::Eta::from_slot);
            let applied = self.etas.ftran_column_at(reached, x, route.mode())?;
            let _ = missing;
            Ok(searched + applied)
        }

        // L x = y oldest eta first, taking only the etas whose pivot row enters the pattern as the
        // pattern grows. Every other eta has x[pivot] == +0.0, which the sweep skips, so the walk
        // gives the sweep's exact bits. An eta's entries lie strictly in rows not yet pivoted when it
        // was created, so any eta they pivot has a strictly larger slot and lands beyond the last
        // slot popped from the forward queue.
        fn ftran_walked(
            &self,
            x: &mut scattered::Scattered<slot::Row>,
            queue: &mut reach::Queue,
        ) -> Result<u64, session::InvariantError> {
            let count = self.etas.count();
            if count == 0 {
                return Ok(0);
            }
            let words = reach::Queue::words(count);
            if (x.count() as u64).saturating_add(words) >= u64::from(count) / 2 {
                return self.etas.ftran_column(x, scattered::Mode::Sparse);
            }
            let missing = session::InvariantError {
                at: "lower::ftran_walked",
            };
            queue.open(count, reach::Direction::Forward);
            let mut touched = x.count() as u64;
            for &row in x.keys_slice() {
                if let Some(eta) = self.links.pivoted(row) {
                    let slot = u32::try_from(eta.slot()).map_err(|_| missing)?;
                    queue.insert_forward(slot)?;
                }
            }
            let (x_values, x_member, x_index) = x.sparse_parts_mut();
            while let Some(slot) = queue.pop_forward() {
                let eta = slot::Eta::from_slot(slot);
                let (pivot, rows, multipliers) = self.etas.eta_slices(eta).ok_or(missing)?;
                let value = *x_values.get(pivot.slot()).ok_or(missing)?;
                touched += 1;
                if value == 0.0 {
                    continue;
                }
                let neg_value = -value;
                touched += rows.len() as u64;
                for (&row, &multiplier) in rows.iter().zip(multipliers) {
                    let row_slot = row.slot();
                    if x_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX)) {
                        x_index.push(row);
                        if let Some(next) = self.links.pivoted(row) {
                            let next_slot = u32::try_from(next.slot()).map_err(|_| missing)?;
                            queue.insert_forward(next_slot)?;
                        }
                    }
                    if let Some(dst) = x_values.get_mut(row_slot) {
                        *dst += multiplier * neg_value;
                    }
                }
            }
            Ok(touched + queue.close())
        }

        // A walk through L reads in links at most 1/8 of what sweeping L reads before it falls back.
        pub(crate) fn btran(
            &mut self,
            x: &mut scattered::Scattered<slot::Row>,
            route: route::Route,
            queue: &mut reach::Queue,
            rows: u32,
        ) -> Result<u64, session::InvariantError> {
            match route {
                route::Route::Reach => {}
                route::Route::Walk if x.tracking() == scattered::Index::Exact => {
                    return self.btran_walked(x, queue, rows);
                }
                route::Route::Walk | route::Route::Sweep(_) => {
                    return self.etas.btran_column(x, route.mode());
                }
            }

            let missing = session::InvariantError { at: "lower::btran" };
            self.reach.start_explore();
            for &row in x.keys_slice() {
                if self.reach.try_mark(row)?
                    && let Some(eta) = self.links.pivoted(row)
                {
                    self.reach.record_place(Lower::place(eta));
                }
            }
            let mut searched: u64 = 0;
            while let Some(row) = self.reach.pop_row() {
                let containing = self.links.containing(row).ok_or(missing)?;
                searched = searched.saturating_add(1 + containing.len() as u64);
                for &(eta, pivot) in containing {
                    if self.reach.try_mark(pivot)? {
                        self.reach.record_place(Lower::place(eta));
                    }
                }
            }
            self.reach
                .sort(reach::Direction::Backward, self.etas.count())?;

            let reached = self.reach.places().map(slot::Eta::from_slot);
            let applied = self.etas.btran_column_at(reached, x, route.mode())?;
            Ok(searched + applied)
        }

        // Lᵀ x = y newest eta first, taking only the etas with an entry in a row the pattern holds,
        // found through the links as the pattern grows. Every other eta's dot product is a sum of
        // zeros, +0.0, which the sweep skips, so the walk gives the sweep's bits. An eta writes only
        // to its pivot row, whose other etas are all older, so each lands beyond the last one taken.
        // A pattern that meets most of L reads more links than the sweep reads entries. So the walk
        // starts only where a row of the pattern, at L's mean of links per row, keeps the links within
        // a share (1/8) of the sweep's reads, and once the links read pass that share the rest of L is
        // swept, which again changes no bit: the sweep from any eta down gives what the walk would.
        fn btran_walked(
            &self,
            x: &mut scattered::Scattered<slot::Row>,
            queue: &mut reach::Queue,
            rows: u32,
        ) -> Result<u64, session::InvariantError> {
            const LINK_VS_SWEEP_RATIO: u64 = 8;

            if self.etas.count() == 0 {
                return Ok(0);
            }
            let swept = u64::from(self.etas.count()) + self.etas.nonzeros() as u64;
            let expected = (x.count() as u64).saturating_mul(self.etas.nonzeros() as u64);
            if (x.count() as u64).saturating_mul(LINK_VS_SWEEP_RATIO) > swept
                || expected.saturating_mul(LINK_VS_SWEEP_RATIO)
                    > swept.saturating_mul(u64::from(rows))
            {
                return self.etas.btran_column(x, scattered::Mode::Sparse);
            }
            let mut touched = x.count() as u64;
            let mut links: u64 = 0;
            for row in x.keys() {
                links += self
                    .links
                    .containing(row)
                    .map_or(0, <[(slot::Eta, slot::Row)]>::len) as u64;
            }
            if links.saturating_mul(LINK_VS_SWEEP_RATIO) > swept {
                return Ok(touched + self.etas.btran_column(x, scattered::Mode::Sparse)?);
            }

            queue.open(self.etas.count(), reach::Direction::Backward);
            for row in x.keys() {
                Lower::enqueue(&self.links, row, queue)?;
            }
            let missing = session::InvariantError {
                at: "lower::btran_walked",
            };
            let mut overflow_slot = None;
            {
                let (x_values, x_member, x_index) = x.sparse_parts_mut();
                while let Some(slot) = queue.pop_backward() {
                    let (pivot, rows, multipliers) = self
                        .etas
                        .eta_slices(slot::Eta::from_slot(slot))
                        .ok_or(missing)?;
                    let mut sum = 0.0;
                    for (&row, &multiplier) in rows.iter().zip(multipliers) {
                        if let Some(&v) = x_values.get(row.slot()) {
                            sum += multiplier * v;
                        }
                    }
                    touched += 1 + rows.len() as u64;
                    if sum == 0.0 {
                        continue;
                    }
                    let pivot_slot = pivot.slot();
                    let added = x_member.insert(u32::try_from(pivot_slot).unwrap_or(u32::MAX));
                    if added {
                        x_index.push(pivot);
                    }
                    *x_values.get_mut(pivot_slot).ok_or(missing)? += -sum;
                    if !added {
                        continue;
                    }
                    let more = self
                        .links
                        .containing(pivot)
                        .map_or(0, <[(slot::Eta, slot::Row)]>::len)
                        as u64;
                    if (links + more).saturating_mul(LINK_VS_SWEEP_RATIO) > swept {
                        overflow_slot = Some(slot);
                        break;
                    }
                    links += Lower::enqueue(&self.links, pivot, queue)?;
                }
            }
            if let Some(slot) = overflow_slot {
                let rest = (0..slot).rev().map(slot::Eta::from_slot);
                touched += self
                    .etas
                    .btran_column_at(rest, x, scattered::Mode::Sparse)?;
                return Ok(touched + links + queue.close());
            }
            Ok(touched + links + queue.close())
        }

        // Queues every eta with an entry in the row; returns the links read.
        fn enqueue(
            links: &Links,
            row: slot::Row,
            queue: &mut reach::Queue,
        ) -> Result<u64, session::InvariantError> {
            let containing = links.containing(row).ok_or(session::InvariantError {
                at: "lower::enqueue",
            })?;

            for &(eta, _) in containing {
                let slot = u32::try_from(eta.slot()).map_err(|_| session::InvariantError {
                    at: "lower::enqueue",
                })?;
                queue.insert_backward(slot)?;
            }
            Ok(containing.len() as u64)
        }

        // An eta's place in L's order is its slot; a row that pivots no eta has none, and the
        // solve applies nothing for it.
        fn place(eta: slot::Eta) -> u32 {
            u32::try_from(eta.slot()).unwrap_or(u32::MAX)
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Lower {
        fn clone(&self) -> Lower {
            Lower {
                rows: self.rows,
                etas: self.etas.clone(),
                links: self.links.clone(),
                reach: self.reach.clone(),
            }
        }

        fn clone_from(&mut self, source: &Lower) {
            self.rows = source.rows;
            self.etas.clone_from(&source.etas);
            self.links.clone_from(&source.links);
            self.reach.clone_from(&source.reach);
        }
    }

    // L's column etas looked up both ways, which a solve needs to find what a sparse right-hand
    // side reaches: the eta each row pivots, and the etas each row has an entry in.
    #[derive(Debug, PartialEq, Eq)]
    struct Links {
        by_pivot: index::Vec<slot::Row, u32>,
        start: Vec<u32>,
        entries: Vec<(slot::Eta, slot::Row)>,
        cursor: Vec<u32>,
    }

    impl Links {
        const NONE: u32 = u32::MAX;

        fn new() -> Links {
            Links {
                by_pivot: index::Vec::new(),
                start: vec![0],
                entries: Vec::new(),
                cursor: Vec::new(),
            }
        }

        fn build(&mut self, lower: &eta::Etas, rows: u32) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError { at: "links::build" };

            self.by_pivot.fill(rows, Links::NONE);
            self.cursor.clear();
            self.cursor.resize(rows as usize + 1, 0);
            for eta in lower.all() {
                let (pivot, entries) = lower.eta(eta).ok_or(missing)?;
                *self.by_pivot.get_mut(pivot).ok_or(missing)? =
                    u32::try_from(eta.slot()).map_err(|_| missing)?;
                for (row, _) in entries {
                    *self.cursor.get_mut(row.slot() + 1).ok_or(missing)? += 1;
                }
            }

            let mut total = 0;
            for count in &mut self.cursor {
                total += *count;
                *count = total;
            }
            self.start.clone_from(&self.cursor);
            self.entries.clear();
            self.entries.resize(
                total as usize,
                (slot::Eta::from_slot(0), slot::Row::from_slot(0)),
            );
            for eta in lower.all() {
                let (pivot, entries) = lower.eta(eta).ok_or(missing)?;
                for (row, _) in entries {
                    let next = self.cursor.get_mut(row.slot()).ok_or(missing)?;
                    *self.entries.get_mut(*next as usize).ok_or(missing)? = (eta, pivot);
                    *next += 1;
                }
            }
            self.cursor.clear();
            Ok(())
        }

        // The eta whose pivot is the row, if it has one.
        #[inline]
        fn pivoted(&self, row: slot::Row) -> Option<slot::Eta> {
            let slot = *self.by_pivot.get(row)?;
            (slot != Links::NONE).then(|| slot::Eta::from_slot(slot))
        }

        // The `(eta, pivot_row)` pairs with an entry in the row, in creation order.
        #[inline]
        fn containing(&self, row: slot::Row) -> Option<&[(slot::Eta, slot::Row)]> {
            let begin = *self.start.get(row.slot())? as usize;
            let end = *self.start.get(row.slot() + 1)? as usize;

            self.entries.get(begin..end)
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl Clone for Links {
        fn clone(&self) -> Links {
            Links {
                by_pivot: self.by_pivot.clone(),
                start: self.start.clone(),
                entries: self.entries.clone(),
                cursor: Vec::new(),
            }
        }

        fn clone_from(&mut self, source: &Links) {
            self.by_pivot.clone_from(&source.by_pivot);
            self.start.clone_from(&source.start);
            self.entries.clone_from(&source.entries);
            self.cursor.clear();
        }
    }

    #[cfg(test)]
    mod tests {
        use crate::factor::eta::lower as factor_lower;
        use crate::factor::route;
        use crate::index::Key as _;
        use crate::slot;
        use crate::sparse::scattered;

        struct Rng(u64);

        impl Rng {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }

            fn below(&mut self, bound: u32) -> u32 {
                u32::try_from(self.next() % u64::from(bound.max(1))).unwrap()
            }

            fn unit(&mut self) -> f64 {
                (self.next() >> 11) as f64 / (1_u64 << 53) as f64 * 2.0 - 1.0
            }
        }

        // Column etas over `rows` rows pivoted in a shuffled order, each with entries only in rows not
        // yet pivoted, as factorising writes them; a few rows stay unpivoted.
        fn lower(rng: &mut Rng, rows: u32, entries: u32) -> factor_lower::Lower {
            let mut order: Vec<u32> = (0..rows).collect();
            for at in (1..order.len()).rev() {
                order.swap(at, rng.below(u32::try_from(at + 1).unwrap()) as usize);
            }
            let mut lower = factor_lower::Lower::new();
            lower
                .rebuild(rows, |etas| {
                    for (at, &pivot) in order.iter().enumerate().take(rows as usize - 3) {
                        let later = order.get(at + 1..).unwrap();
                        for _ in 0..rng.below(entries) {
                            let row = *later.get(rng.below(later.len() as u32) as usize).unwrap();
                            etas.push(slot::Row::from_slot(row), rng.unit());
                        }
                        etas.finish(slot::Row::from_slot(pivot))?;
                    }
                    Ok(())
                })
                .unwrap();
            lower
        }

        fn solve(
            lower: &mut factor_lower::Lower,
            rhs: &[(u32, f64)],
            rows: u32,
            route: route::Route,
        ) -> (Vec<u64>, Vec<u32>, u64) {
            let mut x = scattered::Scattered::new(rows);
            for &(row, value) in rhs {
                x.add(slot::Row::from_slot(row), value, scattered::Mode::Sparse)
                    .unwrap();
            }
            let mut queue = route::Queue::new();
            let touched = lower.btran(&mut x, route, &mut queue, rows).unwrap();
            assert_eq!(queue, route::Queue::new());

            let values = (0..rows)
                .map(|row| x.value(slot::Row::from_slot(row)).unwrap().to_bits())
                .collect();
            let mut pattern: Vec<u32> = x
                .keys()
                .map(|row| u32::try_from(row.slot()).unwrap())
                .collect();
            pattern.sort_unstable();
            (values, pattern, touched)
        }

        // The walk applies only the etas the pattern reaches, newest first, and gives the bits and the
        // pattern of the sweep over every eta and of the reached route, while reading less than the sweep
        // on a sparse right-hand side. Entries of opposite sign that cancel exactly leave rows in the
        // pattern whose value is zero, which the walk follows as the sweep reads them.
        #[test]
        fn walking_l_gives_the_sweeps_bits_and_reads_less() {
            let mut rng = Rng(5);
            let (mut walked, mut swept) = (0, 0);
            for (rows, entries) in [(40, 3), (300, 4), (300, 12)] {
                let mut lower = lower(&mut rng, rows, entries);
                for case in 0..60 {
                    let mut rhs: Vec<(u32, f64)> = (0..=rng.below(4))
                        .map(|_| (rng.below(rows), rng.unit()))
                        .collect();
                    if case % 5 == 0 {
                        let (row, value) = *rhs.first().unwrap();
                        rhs.push((row, -value));
                    }

                    let sweep = solve(
                        &mut lower,
                        &rhs,
                        rows,
                        route::Route::Sweep(scattered::Mode::Sparse),
                    );
                    let walk = solve(&mut lower, &rhs, rows, route::Route::Walk);
                    let reach = solve(&mut lower, &rhs, rows, route::Route::Reach);
                    assert_eq!((&walk.0, &walk.1), (&sweep.0, &sweep.1), "{rows} {case}");
                    assert_eq!((&reach.0, &reach.1), (&sweep.0, &sweep.1), "{rows} {case}");
                    walked += walk.2;
                    swept += sweep.2;
                }
            }
            assert!(walked < swept, "{walked} against {swept}");
        }

        fn solve_ftran(
            lower: &mut factor_lower::Lower,
            rhs: &[(u32, f64)],
            rows: u32,
            route: route::Route,
        ) -> (Vec<u64>, Vec<u32>, u64) {
            let mut x = scattered::Scattered::new(rows);
            for &(row, value) in rhs {
                x.add(slot::Row::from_slot(row), value, scattered::Mode::Sparse)
                    .unwrap();
            }
            let mut queue = route::Queue::new();
            let touched = lower.ftran(&mut x, route, &mut queue).unwrap();
            assert_eq!(queue, route::Queue::new());

            let values = (0..rows)
                .map(|row| x.value(slot::Row::from_slot(row)).unwrap().to_bits())
                .collect();
            let mut pattern: Vec<u32> = x
                .keys()
                .map(|row| u32::try_from(row.slot()).unwrap())
                .collect();
            pattern.sort_unstable();
            (values, pattern, touched)
        }

        // Forward walk through L visits only etas whose pivot row enters the pattern, giving the exact
        // bits and pattern of the sweep and reach routes while reading less on sparse inputs.
        #[test]
        fn walking_l_ftran_gives_the_sweeps_bits_and_reads_less() {
            let mut rng = Rng(11);
            let (mut walked, mut swept) = (0, 0);
            for (rows, entries) in [(40, 3), (300, 4), (300, 12)] {
                let mut lower = lower(&mut rng, rows, entries);
                for case in 0..60 {
                    let mut rhs: Vec<(u32, f64)> = (0..=rng.below(4))
                        .map(|_| (rng.below(rows), rng.unit()))
                        .collect();
                    if case % 5 == 0 {
                        let (row, value) = *rhs.first().unwrap();
                        rhs.push((row, -value));
                    }

                    let sweep = solve_ftran(
                        &mut lower,
                        &rhs,
                        rows,
                        route::Route::Sweep(scattered::Mode::Sparse),
                    );
                    let walk = solve_ftran(&mut lower, &rhs, rows, route::Route::Walk);
                    let reach = solve_ftran(&mut lower, &rhs, rows, route::Route::Reach);
                    assert_eq!((&walk.0, &walk.1), (&sweep.0, &sweep.1), "{rows} {case}");
                    assert_eq!((&reach.0, &reach.1), (&sweep.0, &sweep.1), "{rows} {case}");
                    walked += walk.2;
                    swept += sweep.2;
                }
            }
            assert!(walked < swept, "{walked} against {swept}");
        }
    }
}
