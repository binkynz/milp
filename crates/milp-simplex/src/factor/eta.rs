//! Eta files for L and Forrest-Tomlin row etas.
//!
//! # References
//!
//! - J. J. H. Forrest, J. A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.
//! - Leena M. Suhl, Uwe H. Suhl (1993). A fast LU update for linear programming. Annals of Operations Research 43(1):33-47.

use crate::index::Key as _;
use crate::sparse::scattered;
use crate::{index, invariant};

// A file of etas, each a pivot row and its entries: L's column etas from factorising, or the
// row etas the Forrest-Tomlin updates append. Every solve returns the entries and etas it
// visited.
#[derive(Debug, PartialEq)]
pub(crate) struct Etas {
    pivot: Vec<index::Row>,
    start: Vec<u32>,
    index: Vec<index::Row>,
    value: Vec<f64>,
    // Lazy bitset index mapping each row slot to the mask of row-eta indices `< 512` that
    // reference it, used by `ftran_row` in hypersparse/sparse mode to skip disjoint etas.
    row_mask: Vec<[u128; 4]>,
    dirty_rows: Vec<index::Row>,
    indexed_etas: usize,
}

type Entries<'a> = std::iter::Zip<std::slice::Iter<'a, index::Row>, std::slice::Iter<'a, f64>>;

impl Etas {
    pub(crate) fn new() -> Etas {
        Etas {
            pivot: Vec::new(),
            start: vec![0],
            index: Vec::new(),
            value: Vec::new(),
            row_mask: Vec::new(),
            dirty_rows: Vec::new(),
            indexed_etas: 0,
        }
    }

    pub(crate) fn clear(&mut self) {
        self.pivot.clear();
        self.start.clear();
        self.start.push(0);
        self.index.clear();
        self.value.clear();
        for row in self.dirty_rows.drain(..) {
            if let Some(mask) = self.row_mask.get_mut(row.slot()) {
                *mask = [0; 4];
            }
        }
        self.indexed_etas = 0;
    }

    pub(crate) fn nonzeros(&self) -> usize {
        self.index.len()
    }

    pub(crate) fn count(&self) -> u32 {
        u32::try_from(self.pivot.len()).unwrap_or(u32::MAX)
    }

    // Every eta, oldest first.
    pub(crate) fn all(&self) -> impl DoubleEndedIterator<Item = index::Eta> + use<> {
        (0..self.count()).map(index::Eta::from_slot)
    }

    pub(crate) fn push(&mut self, row: index::Row, value: f64) {
        self.index.push(row);
        self.value.push(value);
    }

    pub(crate) fn finish(&mut self, pivot: index::Row) -> Result<(), invariant::Error> {
        let end =
            u32::try_from(self.index.len()).map_err(|_| invariant::Error { at: "eta::finish" })?;

        if self.start.last().is_some_and(|&start| start < end) {
            self.pivot.push(pivot);
            self.start.push(end);
        }
        Ok(())
    }

    pub(crate) fn pivot(&self, eta: index::Eta) -> Option<index::Row> {
        self.pivot.get(eta.slot()).copied()
    }

    pub(crate) fn eta_rows(&self, eta: index::Eta) -> Option<&[index::Row]> {
        let begin = *self.start.get(eta.slot())? as usize;
        let end = *self.start.get(eta.slot() + 1)? as usize;

        self.index.get(begin..end)
    }

    pub(crate) fn eta_slices(
        &self,
        eta: index::Eta,
    ) -> Option<(index::Row, &[index::Row], &[f64])> {
        let pivot = self.pivot(eta)?;
        let (rows, values) = self.eta_entries(eta)?;

        Some((pivot, rows, values))
    }

    fn eta_entries(&self, eta: index::Eta) -> Option<(&[index::Row], &[f64])> {
        let begin = *self.start.get(eta.slot())? as usize;
        let end = *self.start.get(eta.slot() + 1)? as usize;
        let rows = self.index.get(begin..end)?;
        let values = self.value.get(begin..end)?;

        Some((rows, values))
    }

    pub(crate) fn eta(&self, eta: index::Eta) -> Option<(index::Row, Entries<'_>)> {
        let (pivot, rows, values) = self.eta_slices(eta)?;

        Some((pivot, rows.iter().zip(values.iter())))
    }

    // Column etas in creation order: x_k −= l_k · x_pivot.
    pub(crate) fn ftran_column(
        &self,
        x: &mut scattered::Scattered<index::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, invariant::Error> {
        if self.pivot.is_empty() {
            return Ok(0);
        }
        let missing = invariant::Error {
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
        etas: impl Iterator<Item = index::Eta>,
        x: &mut scattered::Scattered<index::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, invariant::Error> {
        let missing = invariant::Error {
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
        x: &mut scattered::Scattered<index::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, invariant::Error> {
        if self.pivot.is_empty() {
            return Ok(0);
        }
        let missing = invariant::Error {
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
        etas: impl Iterator<Item = index::Eta>,
        x: &mut scattered::Scattered<index::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, invariant::Error> {
        let missing = invariant::Error {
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

    fn sync_row_mask(
        &mut self,
        rows_len: usize,
        missing: invariant::Error,
    ) -> Result<(), invariant::Error> {
        if self.row_mask.len() < rows_len {
            self.row_mask.resize(rows_len, [0; 4]);
        }
        let target = self.pivot.len().min(512);
        while self.indexed_etas < target {
            let k = self.indexed_etas;
            let word = k >> 7;
            let bit_idx = u32::try_from(k & 127).unwrap_or(127);
            let bit = 1_u128 << bit_idx;
            let begin = *self.start.get(k).ok_or(missing)? as usize;
            let end = *self.start.get(k + 1).ok_or(missing)? as usize;
            for &row in self.index.get(begin..end).ok_or(missing)? {
                let mask = self.row_mask.get_mut(row.slot()).ok_or(missing)?;
                if *mask == [0; 4] {
                    self.dirty_rows.push(row);
                }
                if let Some(slot) = mask.get_mut(word) {
                    *slot |= bit;
                }
            }
            self.indexed_etas += 1;
        }
        Ok(())
    }

    // Row etas in creation order: x_pivot −= r_kᵀx.
    pub(crate) fn ftran_row(
        &mut self,
        x: &mut scattered::Scattered<index::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, invariant::Error> {
        if self.pivot.is_empty() {
            return Ok(0);
        }
        let missing = invariant::Error {
            at: "eta::ftran_row",
        };
        let mut touched: u64 = 0;

        match mode {
            scattered::Mode::Sparse if x.tracking() == scattered::Index::Exact => {
                self.sync_row_mask(x.values().len(), missing)?;
                let (x_values, x_member, x_index) = x.sparse_parts_mut();
                let (mut a0, mut a1, mut a2, mut a3) = (0_u128, 0_u128, 0_u128, 0_u128);
                for &row in x_index.iter() {
                    if let Some(&[m0, m1, m2, m3]) = self.row_mask.get(row.slot()) {
                        a0 |= m0;
                        a1 |= m1;
                        a2 |= m2;
                        a3 |= m3;
                    }
                }
                let mut active = [a0, a1, a2, a3];
                for word in 0..4_usize {
                    let word_base = word << 7;
                    loop {
                        let bits = active.get(word).copied().unwrap_or(0);
                        if bits == 0 {
                            break;
                        }
                        let bit_idx = bits.trailing_zeros();
                        if let Some(slot) = active.get_mut(word) {
                            *slot &= !(1_u128 << bit_idx);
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
                            if x_member.insert(u32::try_from(pivot_slot).unwrap_or(u32::MAX)) {
                                x_index.push(pivot);
                            }
                            *x_values.get_mut(pivot_slot).ok_or(missing)? += -sum;
                            if let Some(&mask) = self.row_mask.get(pivot_slot) {
                                let after = bit_idx
                                    .checked_add(1)
                                    .and_then(|shift| 1_u128.checked_shl(shift))
                                    .map_or(0, |b| !(b - 1));
                                if let Some((dst, m)) = active.get_mut(word).zip(mask.get(word)) {
                                    *dst |= m & after;
                                }
                                for (dst, &m) in active
                                    .get_mut((word + 1)..4)
                                    .unwrap_or_default()
                                    .iter_mut()
                                    .zip(mask.get((word + 1)..4).unwrap_or_default())
                                {
                                    *dst |= m;
                                }
                            }
                        }
                    }
                }
                if self.pivot.len() > 512
                    && let (Some(tail_pivots), Some(tail_starts)) =
                        (self.pivot.get(512..), self.start.get(512..))
                {
                    for (&pivot, span) in tail_pivots.iter().zip(tail_starts.windows(2)) {
                        let &[begin, end] = span else {
                            return Err(missing);
                        };
                        let begin = usize::try_from(begin).map_err(|_| missing)?;
                        let end = usize::try_from(end).map_err(|_| missing)?;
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
                            if x_member.insert(u32::try_from(pivot_slot).unwrap_or(u32::MAX)) {
                                x_index.push(pivot);
                            }
                            *x_values.get_mut(pivot_slot).ok_or(missing)? += -sum;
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
        &self,
        x: &mut scattered::Scattered<index::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, invariant::Error> {
        if self.pivot.is_empty() {
            return Ok(0);
        }
        let missing = invariant::Error {
            at: "eta::btran_row",
        };
        let mut touched: u64 = 0;

        match mode {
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
            row_mask: self.row_mask.clone(),
            dirty_rows: self.dirty_rows.clone(),
            indexed_etas: self.indexed_etas,
        }
    }

    fn clone_from(&mut self, source: &Etas) {
        self.pivot.clone_from(&source.pivot);
        self.start.clone_from(&source.start);
        self.index.clone_from(&source.index);
        self.value.clone_from(&source.value);
        self.row_mask.clone_from(&source.row_mask);
        self.dirty_rows.clone_from(&source.dirty_rows);
        self.indexed_etas = source.indexed_etas;
    }
}
