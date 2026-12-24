//! Liveness, count-bucket maintenance, and parking state for [`super::Active`].

use milp_core::index;

use crate::factor::submatrix;
use crate::{session, slot};

// The live rows and positions bucketed by how many active entries each has. A line the
// Markowitz search found no acceptable pivot in leaves its bucket until something that decides
// acceptability changes: its own entries, or for a row the maximum of one of its columns, which
// matters only when it may have fallen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Counts {
    rows: super::Buckets<slot::Row>,
    columns: super::Buckets<slot::Position>,
    parked: Parked,
}

impl Counts {
    pub(super) fn new() -> Counts {
        Counts {
            rows: super::Buckets::new(),
            columns: super::Buckets::new(),
            parked: Parked::new(),
        }
    }

    pub(super) fn reset(&mut self, size: u32) {
        self.rows.reset(size, size);
        self.columns.reset(size, size);
        self.parked.reset(size);
    }

    pub(super) fn rows(&self) -> &super::Buckets<slot::Row> {
        &self.rows
    }

    pub(super) fn columns(&self) -> &super::Buckets<slot::Position> {
        &self.columns
    }

    pub(super) fn advance_smallest(&mut self, next: u32) {
        self.rows.advance_smallest(next);
        self.columns.advance_smallest(next);
    }

    pub(super) fn sort(
        &mut self,
        live: &Live,
        matrix: &submatrix::Submatrix,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"counts::sort",
        };

        for row in live.rows() {
            self.rows
                .push_new(row, matrix.row_length(row).ok_or(missing)?)?;
        }
        for position in live.columns() {
            self.columns
                .push_new(position, matrix.column_length(position).ok_or(missing)?)?;
        }
        Ok(())
    }

    pub(super) fn requeue_column(
        &mut self,
        position: slot::Position,
        matrix: &submatrix::Submatrix,
    ) -> Result<(), session::InvariantError> {
        let length = matrix
            .column_length(position)
            .ok_or(session::InvariantError {
                at: &"counts::requeue_column",
            })?;

        self.columns.set(position, length)
    }

    pub(super) fn retire(
        &mut self,
        row: slot::Row,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        if self.parked.any() {
            self.parked.release(row)?;
        }
        self.rows.remove(row)?;
        self.columns.remove(position)
    }

    pub(super) fn park_row(&mut self, row: slot::Row) -> Result<(), session::InvariantError> {
        self.rows.remove(row)?;
        self.parked.park(row)
    }

    // A column's acceptable pivots depend on its own entries alone, so only a step that touches
    // it brings it back.
    pub(super) fn park_column(
        &mut self,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.columns.remove(position)
    }

    // Re-buckets what the latest elimination step changed, and every parked row with an entry in
    // a column whose maximum may have fallen. Returns the rows looked at for parked ones.
    pub(super) fn refresh(
        &mut self,
        step: &submatrix::Step,
        matrix: &submatrix::Submatrix,
        maxima: &submatrix::Maxima,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"counts::refresh",
        };
        let touched_cols = step.touched_columns();
        for &position in touched_cols {
            self.columns
                .set(position, matrix.column_length(position).ok_or(missing)?)?;
        }
        let touched_rows = step.touched_rows();
        if !self.parked.any() {
            for &row in touched_rows {
                self.rows.set(row, matrix.row_length(row).ok_or(missing)?)?;
            }
            return Ok(0);
        }

        for &row in touched_rows {
            self.parked.release(row)?;
            self.rows.set(row, matrix.row_length(row).ok_or(missing)?)?;
        }

        if !self.parked.any() {
            return Ok(0);
        }

        let mut looked: u64 = 0;
        for &position in touched_cols {
            if maxima.known(position).is_some() {
                continue;
            }
            let len = matrix.column_length(position).ok_or(missing)?;
            looked = looked.saturating_add(u64::from(len));
            if !self.parked.any() {
                continue;
            }
            let rows = matrix.column(position).ok_or(missing)?;
            for &(row, _) in rows {
                if self.parked.release(row)? == Parking::Parked {
                    self.rows.set(row, matrix.row_length(row).ok_or(missing)?)?;
                    if !self.parked.any() {
                        break;
                    }
                }
            }
        }
        Ok(looked)
    }
}

// Which rows and positions are still in the active submatrix, and how many pivots remain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Live {
    rows: index::Vec<slot::Row, Liveness>,
    columns: index::Vec<slot::Position, Liveness>,
    remaining: u32,
}

impl Live {
    pub(super) fn new() -> Live {
        Live {
            rows: index::Vec::new(),
            columns: index::Vec::new(),
            remaining: 0,
        }
    }

    pub(super) fn reset(&mut self, size: u32) {
        self.rows.fill(size, Liveness::Out);
        self.columns.fill(size, Liveness::Out);
        self.remaining = 0;
    }

    pub(super) fn activate(
        &mut self,
        row: slot::Row,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.mark(row, position, Liveness::Live)?;
        self.remaining += 1;
        Ok(())
    }

    pub(super) fn retire(
        &mut self,
        row: slot::Row,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.mark(row, position, Liveness::Out)?;
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(session::InvariantError {
                at: &"live::retire",
            })?;
        Ok(())
    }

    pub(super) fn remaining(&self) -> u32 {
        self.remaining
    }

    pub(super) fn row(&self, row: slot::Row) -> Liveness {
        self.rows.get(row).copied().unwrap_or(Liveness::Out)
    }

    pub(super) fn rows(&self) -> impl Iterator<Item = slot::Row> + '_ {
        self.rows
            .iter()
            .filter(|&(_, &liveness)| liveness == Liveness::Live)
            .map(|(row, _)| row)
    }

    pub(super) fn columns(&self) -> impl Iterator<Item = slot::Position> + '_ {
        self.columns
            .iter()
            .filter(|&(_, &liveness)| liveness == Liveness::Live)
            .map(|(position, _)| position)
    }

    fn mark(
        &mut self,
        row: slot::Row,
        position: slot::Position,
        liveness: Liveness,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: &"live::mark" };

        *self.rows.get_mut(row).ok_or(missing)? = liveness;
        *self.columns.get_mut(position).ok_or(missing)? = liveness;
        Ok(())
    }
}

// Whether a row or basis position is still part of the active submatrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Liveness {
    Live,
    Out,
}

// The rows the Markowitz search set aside, and how many there are, so that a factorisation
// without any pays nothing to look for them.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Parked {
    rows: index::Vec<slot::Row, Parking>,
    count: u32,
}

impl Parked {
    fn new() -> Parked {
        Parked {
            rows: index::Vec::new(),
            count: 0,
        }
    }

    fn reset(&mut self, size: u32) {
        self.rows.fill(size, Parking::Bucketed);
        self.count = 0;
    }

    #[inline]
    fn any(&self) -> bool {
        self.count > 0
    }

    fn park(&mut self, row: slot::Row) -> Result<(), session::InvariantError> {
        let parking = self.rows.get_mut(row).ok_or(session::InvariantError {
            at: &"parked::park",
        })?;

        if *parking == Parking::Bucketed {
            *parking = Parking::Parked;
            self.count += 1;
        }
        Ok(())
    }

    // Returns where the row was, avoiding stores when already bucketed.
    #[inline]
    fn release(&mut self, row: slot::Row) -> Result<Parking, session::InvariantError> {
        let parking = self.rows.get_mut(row).ok_or(session::InvariantError {
            at: &"parked::release",
        })?;
        if *parking == Parking::Parked {
            *parking = Parking::Bucketed;
            self.count = self.count.saturating_sub(1);
            Ok(Parking::Parked)
        } else {
            Ok(Parking::Bucketed)
        }
    }
}

// Whether a live row waits in its count bucket for the Markowitz search, or is set aside because
// none of its entries passed the threshold test and none has changed since.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Parking {
    Bucketed,
    Parked,
}
