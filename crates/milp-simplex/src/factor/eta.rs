//! Eta files for L and Forrest-Tomlin row etas.
//!
//! # References
//!
//! - J. J. H. Forrest, J. A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.
//! - Leena M. Suhl, Uwe H. Suhl (1993). A fast LU update for linear programming. Annals of Operations Research 43(1):33-47.

mod row;

use milp_core::index::Key as _;

use crate::factor::route;
use crate::sparse::{bitmap, scattered};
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
    row_index: row::RowIndex,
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
            row_index: row::RowIndex::default(),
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

    // The eta's rows as a search through L reads them.
    #[inline]
    pub(crate) fn eta_line(&self, eta: slot::Eta) -> Option<route::Line<'_, slot::Row>> {
        let begin = *self.start.get(eta.slot())? as usize;
        let end = *self.start.get(eta.slot() + 1)? as usize;

        Some(route::Line {
            pool: &self.index,
            begin,
            length: end.checked_sub(begin)?,
        })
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
                    axpy_sparse(rows, multipliers, neg_value, x_values, x_member, x_index)?;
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
                    axpy_sparse(rows, multipliers, neg_value, x_values, x_member, x_index)?;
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
                    let sum = dot_rows(rows, multipliers, x_values);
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
                    let sum = dot_rows(rows, multipliers, values);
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
                    let sum = dot_rows(rows, multipliers, x_values);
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
                    let sum = dot_rows(rows, multipliers, values);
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
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Etas {
    fn clone(&self) -> Etas {
        Etas {
            pivot: self.pivot.clone(),
            start: self.start.clone(),
            index: self.index.clone(),
            value: self.value.clone(),
            row_index: row::RowIndex::default(),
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

#[inline]
pub(super) fn dot_rows(rows: &[slot::Row], multipliers: &[f64], values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let (r_chunks, r_rem) = rows.as_chunks::<4>();
    let (m_chunks, m_rem) = multipliers.as_chunks::<4>();
    for (&[r0, r1, r2, r3], &[m0, m1, m2, m3]) in r_chunks.iter().zip(m_chunks) {
        if let Some(&v) = values.get(r0.slot()) {
            sum += m0 * v;
        }
        if let Some(&v) = values.get(r1.slot()) {
            sum += m1 * v;
        }
        if let Some(&v) = values.get(r2.slot()) {
            sum += m2 * v;
        }
        if let Some(&v) = values.get(r3.slot()) {
            sum += m3 * v;
        }
    }
    for (&row, &multiplier) in r_rem.iter().zip(m_rem) {
        if let Some(&v) = values.get(row.slot()) {
            sum += multiplier * v;
        }
    }
    sum
}

#[inline]
pub(super) fn axpy_sparse(
    rows: &[slot::Row],
    multipliers: &[f64],
    scale: f64,
    x_values: &mut [f64],
    x_member: &mut bitmap::Bitmap,
    x_index: &mut Vec<slot::Row>,
) -> Result<(), session::InvariantError> {
    let missing = session::InvariantError {
        at: "eta::ftran_column",
    };
    let (r_chunks, r_rem) = rows.as_chunks::<4>();
    let (m_chunks, m_rem) = multipliers.as_chunks::<4>();
    for (&[r0, r1, r2, r3], &[m0, m1, m2, m3]) in r_chunks.iter().zip(m_chunks) {
        for (row, multiplier) in [(r0, m0), (r1, m1), (r2, m2), (r3, m3)] {
            let row_slot = row.slot();
            let value = x_values.get_mut(row_slot).ok_or(missing)?;
            // A nonzero slot is already a member, so only a zero one needs the bitmap.
            if *value == 0.0 && x_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX)) {
                x_index.push(row);
            }
            *value += multiplier * scale;
        }
    }
    for (&row, &multiplier) in r_rem.iter().zip(m_rem) {
        let row_slot = row.slot();
        let value = x_values.get_mut(row_slot).ok_or(missing)?;
        // A nonzero slot is already a member, so only a zero one needs the bitmap.
        if *value == 0.0 && x_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX)) {
            x_index.push(row);
        }
        *value += multiplier * scale;
    }
    Ok(())
}
