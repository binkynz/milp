//! Eta files for L and Forrest-Tomlin row etas.
//!
//! # References
//!
//! - J. J. H. Forrest, J. A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.
//! - Leena M. Suhl, Uwe H. Suhl (1993). A fast LU update for linear programming. Annals of Operations Research 43(1):33-47.

mod row;

use milp_core::index::Key as _;

use crate::sparse::{bitmap, scattered};
use crate::{session, slot};

// A file of etas, each a pivot row and its entries: L's column etas from factorising, or the
// row etas the Forrest-Tomlin updates append. Every solve returns the entries and etas it
// visited.
#[derive(Debug)]
pub(crate) struct Etas {
    heads: Vec<Head>,
    entries: Vec<Entry>,
    row_index: row::RowIndex,
}

// An eta's pivot row beside the span of its entries, so reaching an eta costs one cache line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Head {
    pub(super) pivot: slot::Row,
    begin: u32,
    end: u32,
}

// What a solve reads of an entry, side by side because most etas hold one or two. `place` is the
// entry row's place in L's order, which only L sets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Entry {
    pub(super) value: f64,
    pub(super) row: slot::Row,
    pub(super) place: u32,
}

impl PartialEq for Etas {
    fn eq(&self, other: &Etas) -> bool {
        self.heads == other.heads && self.entries == other.entries
    }
}

impl Etas {
    pub(crate) fn new() -> Etas {
        Etas {
            heads: Vec::new(),
            entries: Vec::new(),
            row_index: row::RowIndex::default(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.heads.clear();
        self.entries.clear();
        self.row_index.clear();
    }

    pub(crate) fn nonzeros(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn count(&self) -> u32 {
        u32::try_from(self.heads.len()).unwrap_or(u32::MAX)
    }

    pub(crate) fn push(&mut self, row: slot::Row, value: f64) {
        self.entries.push(Entry {
            value,
            row,
            place: 0,
        });
    }

    pub(crate) fn finish(&mut self, pivot: slot::Row) -> Result<(), session::InvariantError> {
        let end = u32::try_from(self.entries.len())
            .map_err(|_| session::InvariantError { at: &"eta::finish" })?;
        let begin = self.heads.last().map_or(0, |head| head.end);

        if begin < end {
            self.heads.push(Head { pivot, begin, end });
        }
        Ok(())
    }

    // Every eta's head, oldest first.
    pub(super) fn heads(&self) -> &[Head] {
        &self.heads
    }

    // Every entry, an eta's side by side.
    pub(super) fn entries_mut(&mut self) -> &mut [Entry] {
        &mut self.entries
    }

    // The eta's pivot row and its entries.
    #[inline]
    pub(super) fn eta(&self, eta: u32) -> Option<(slot::Row, &[Entry])> {
        let head = self.heads.get(eta as usize)?;

        Some((head.pivot, self.line(head)?))
    }

    #[inline]
    pub(super) fn line(&self, head: &Head) -> Option<&[Entry]> {
        self.entries.get(head.begin as usize..head.end as usize)
    }

    // Column etas in creation order: x_k −= l_k · x_pivot.
    pub(crate) fn ftran_column(
        &self,
        x: &mut scattered::Scattered<slot::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, session::InvariantError> {
        if self.heads.is_empty() {
            return Ok(0);
        }
        let missing = session::InvariantError {
            at: &"eta::ftran_column",
        };
        let mut touched: u64 = 0;

        match mode {
            scattered::Mode::Sparse => {
                let (x_values, x_member, x_index) = x.sparse_parts_mut();
                for head in &self.heads {
                    let value = *x_values.get(head.pivot.slot()).ok_or(missing)?;
                    touched += 1;
                    if value == 0.0 {
                        continue;
                    }
                    let line = self.line(head).ok_or(missing)?;
                    touched += line.len() as u64;
                    axpy_sparse(line, -value, x_values, x_member, x_index)?;
                }
            }
            scattered::Mode::Dense => {
                let mut wrote = false;
                let values = x.values_mut();
                for head in &self.heads {
                    let value = *values.get(head.pivot.slot()).ok_or(missing)?;
                    touched += 1;
                    if value == 0.0 {
                        continue;
                    }
                    let line = self.line(head).ok_or(missing)?;
                    touched += line.len() as u64;
                    axpy_dense(line, -value, values)?;
                    wrote = true;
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
        self.btran_column_before(self.count(), x, mode)
    }

    // The transposed column etas created before `end`, newest first.
    pub(crate) fn btran_column_before(
        &self,
        end: u32,
        x: &mut scattered::Scattered<slot::Row>,
        mode: scattered::Mode,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"eta::btran_column",
        };
        let heads = self.heads.get(..end as usize).ok_or(missing)?;
        if heads.is_empty() {
            return Ok(0);
        }
        let mut touched: u64 = 0;

        match mode {
            scattered::Mode::Sparse => {
                let (x_values, x_member, x_index) = x.sparse_parts_mut();
                for head in heads.iter().rev() {
                    let line = self.line(head).ok_or(missing)?;
                    let sum = dot(line, x_values);
                    touched += 1 + line.len() as u64;
                    if sum != 0.0 {
                        let pivot_slot = head.pivot.slot();
                        if x_member.insert(u32::try_from(pivot_slot).unwrap_or(u32::MAX)) {
                            x_index.push(head.pivot);
                        }
                        *x_values.get_mut(pivot_slot).ok_or(missing)? += -sum;
                    }
                }
            }
            scattered::Mode::Dense => {
                let mut wrote = false;
                let values = x.values_mut();
                for head in heads.iter().rev() {
                    let line = self.line(head).ok_or(missing)?;
                    let sum = dot(line, values);
                    touched += 1 + line.len() as u64;
                    if sum != 0.0 {
                        *values.get_mut(head.pivot.slot()).ok_or(missing)? += -sum;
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
            heads: self.heads.clone(),
            entries: self.entries.clone(),
            row_index: row::RowIndex::default(),
        }
    }

    fn clone_from(&mut self, source: &Etas) {
        self.heads.clone_from(&source.heads);
        self.entries.clone_from(&source.entries);
        self.row_index.clear();
    }
}

#[inline]
pub(super) fn dot(line: &[Entry], values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for entry in line {
        if let Some(&value) = values.get(entry.row.slot()) {
            sum += entry.value * value;
        }
    }
    sum
}

#[inline]
fn axpy_dense(
    line: &[Entry],
    scale: f64,
    values: &mut [f64],
) -> Result<(), session::InvariantError> {
    let missing = session::InvariantError {
        at: &"eta::axpy_dense",
    };
    for entry in line {
        *values.get_mut(entry.row.slot()).ok_or(missing)? += entry.value * scale;
    }
    Ok(())
}

#[inline]
fn axpy_sparse(
    line: &[Entry],
    scale: f64,
    x_values: &mut [f64],
    x_member: &mut bitmap::Bitmap,
    x_index: &mut Vec<slot::Row>,
) -> Result<(), session::InvariantError> {
    let missing = session::InvariantError {
        at: &"eta::axpy_sparse",
    };
    for entry in line {
        let row_slot = entry.row.slot();
        let target = x_values.get_mut(row_slot).ok_or(missing)?;
        // A nonzero slot is already a member, so only a zero one needs the bitmap.
        if *target == 0.0 && x_member.insert(u32::try_from(row_slot).unwrap_or(u32::MAX)) {
            x_index.push(entry.row);
        }
        *target += entry.value * scale;
    }
    Ok(())
}
