//! Active submatrix liveness, count bucketing, and line parking.
//!
//! Parks rows and columns with no acceptable pivot until an elimination step changes their entries or lowers a column's maximum, and tracks active min/max bucket bounds.
//!
//! # References
//!
//! - I. S. Duff, A. M. Erisman, J. K. Reid (1986). Direct Methods for Sparse Matrices. Oxford University Press (Clarendon Press), Oxford.
//! - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.

use crate::factor::{eta, submatrix, upper};
use crate::{index, slot};
use crate::{policy, session};

const NONE: u32 = u32::MAX;

// Doubly-linked count buckets grouping keys by their current active entry count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Buckets<I> {
    head: Vec<u32>,
    next: index::Vec<I, u32>,
    previous: index::Vec<I, u32>,
    count: index::Vec<I, u32>,
    smallest: u32,
    largest: u32,
}

impl<I: index::Key> Buckets<I> {
    #[inline]
    pub(crate) fn first(&self, count: u32) -> Option<I> {
        let slot = *self.head.get(count as usize)?;
        (slot != NONE).then(|| I::from_slot(slot))
    }

    #[inline]
    pub(crate) fn next(&self, member: I) -> Option<I> {
        let slot = *self.next.get(member)?;
        (slot != NONE).then(|| I::from_slot(slot))
    }

    #[inline]
    pub(crate) fn smallest(&self) -> u32 {
        self.smallest
    }

    #[inline]
    pub(crate) fn largest(&self) -> u32 {
        self.largest
    }

    fn advance_smallest(&mut self, next: u32) {
        if next > self.smallest {
            self.smallest = next;
        }
    }

    fn new() -> Buckets<I> {
        Buckets {
            head: Vec::new(),
            next: index::Vec::new(),
            previous: index::Vec::new(),
            count: index::Vec::new(),
            smallest: 1,
            largest: 0,
        }
    }

    fn reset(&mut self, members: u32, counts: u32) {
        self.head.clear();
        self.head.resize(counts as usize + 1, NONE);
        self.next.fill(members, NONE);
        self.previous.fill(members, NONE);
        self.count.fill(members, NONE);
        self.smallest = counts.saturating_add(1);
        self.largest = 0;
    }

    fn set(&mut self, member: I, count: u32) -> Result<(), session::InvariantError> {
        self.remove(member)?;

        let missing = session::InvariantError { at: "bucket::set" };
        let member_slot = u32::try_from(member.slot()).map_err(|_| missing)?;
        let head = self.head.get_mut(count as usize).ok_or(missing)?;
        let old = *head;
        *head = member_slot;

        if old != NONE {
            *self.previous.get_mut(I::from_slot(old)).ok_or(missing)? = member_slot;
        }
        *self.next.get_mut(member).ok_or(missing)? = old;
        *self.previous.get_mut(member).ok_or(missing)? = NONE;
        *self.count.get_mut(member).ok_or(missing)? = count;
        if count >= 1 && count < self.smallest {
            self.smallest = count;
        }
        if count > self.largest {
            self.largest = count;
        }
        Ok(())
    }

    fn remove(&mut self, member: I) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "bucket::remove",
        };
        let count_slot = self.count.get_mut(member).ok_or(missing)?;
        let count = *count_slot;
        if count == NONE {
            return Ok(());
        }
        *count_slot = NONE;
        let next_slot = self.next.get_mut(member).ok_or(missing)?;
        let next = *next_slot;
        *next_slot = NONE;
        let prev_slot = self.previous.get_mut(member).ok_or(missing)?;
        let previous = *prev_slot;
        *prev_slot = NONE;

        if previous != NONE {
            *self.next.get_mut(I::from_slot(previous)).ok_or(missing)? = next;
        } else {
            *self.head.get_mut(count as usize).ok_or(missing)? = next;
        }
        if next != NONE {
            *self.previous.get_mut(I::from_slot(next)).ok_or(missing)? = previous;
        }
        Ok(())
    }
}

// The part of the basis not yet pivoted: its entries, which rows and positions are still in it,
// their entry counts by bucket, their largest magnitudes, and the work lists of the latest
// elimination step.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Active {
    matrix: submatrix::Submatrix,
    live: Live,
    counts: Counts,
    maxima: submatrix::Maxima,
    step: submatrix::Step,
}

impl Active {
    pub(crate) fn new() -> Active {
        Active {
            matrix: submatrix::Submatrix::new(),
            live: Live::new(),
            counts: Counts::new(),
            maxima: submatrix::Maxima::new(),
            step: submatrix::Step::new(),
        }
    }

    pub(crate) fn reset(&mut self, size: u32) {
        self.matrix.reset(size);
        self.counts.reset(size);
        self.maxima.reset(size);
        self.live.reset(size);
    }

    pub(crate) fn insert(
        &mut self,
        row: slot::Row,
        position: slot::Position,
        value: f64,
    ) -> Result<(), session::InvariantError> {
        self.matrix.insert(row, position, value)
    }

    pub(crate) fn activate(
        &mut self,
        row: slot::Row,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.live.activate(row, position)
    }

    pub(crate) fn sort(&mut self) -> Result<(), session::InvariantError> {
        self.counts.sort(&self.live, &self.matrix)
    }

    pub(crate) fn remaining(&self) -> u32 {
        self.live.remaining()
    }

    pub(crate) fn nonzeros(&self) -> u64 {
        self.matrix.nonzeros()
    }

    pub(crate) fn advance_smallest(&mut self, next: u32) {
        self.counts.advance_smallest(next);
    }

    pub(crate) fn row_buckets(&self) -> &Buckets<slot::Row> {
        self.counts.rows()
    }

    pub(crate) fn column_buckets(&self) -> &Buckets<slot::Position> {
        self.counts.columns()
    }

    pub(crate) fn row_live(&self, row: slot::Row) -> bool {
        self.live.row(row) == Liveness::Live
    }

    pub(crate) fn column_live(&self, position: slot::Position) -> bool {
        self.live.column(position) == Liveness::Live
    }

    pub(crate) fn live_rows(&self) -> impl Iterator<Item = slot::Row> + '_ {
        self.live.rows()
    }

    pub(crate) fn live_columns(&self) -> impl Iterator<Item = slot::Position> + '_ {
        self.live.columns()
    }

    pub(crate) fn row(&self, row: slot::Row) -> Option<&[(slot::Position, f64, u32)]> {
        self.matrix.row(row)
    }

    pub(crate) fn column(&self, position: slot::Position) -> Option<&[(slot::Row, u32)]> {
        self.matrix.column(position)
    }

    pub(crate) fn row_length(&self, row: slot::Row) -> Option<u32> {
        self.matrix.row_length(row)
    }

    pub(crate) fn column_length(&self, position: slot::Position) -> Option<u32> {
        self.matrix.column_length(position)
    }

    // The value at the end of one of a position's pattern entries.
    #[inline]
    pub(crate) fn at_with_row_length(
        &self,
        position: slot::Position,
        entry: (slot::Row, u32),
    ) -> Option<(f64, u32)> {
        self.matrix.at_with_row_length(position, entry)
    }

    pub(crate) fn touched_rows(&self) -> &[slot::Row] {
        self.step.touched_rows()
    }

    pub(crate) fn touched_columns(&self) -> &[slot::Position] {
        self.step.touched_columns()
    }

    // Reads an entry directly from its twin `(row, slot)` without scanning the line.
    #[inline]
    pub(crate) fn at(&self, position: slot::Position, entry: (slot::Row, u32)) -> Option<f64> {
        self.matrix.at(position, entry)
    }

    pub(crate) fn maximum(
        &mut self,
        position: slot::Position,
    ) -> Result<f64, session::InvariantError> {
        self.maxima.know(position, &self.matrix)
    }

    // Makes the maximum of every position in the row known, for `known_maximum` to read.
    pub(crate) fn know_maxima(&mut self, row: slot::Row) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "active::know_maxima",
        };

        for &(position, _, _) in self.matrix.row(row).ok_or(missing)? {
            self.maxima.know(position, &self.matrix)?;
        }
        Ok(())
    }

    pub(crate) fn known_maximum(&self, position: slot::Position) -> Option<f64> {
        self.maxima.known(position)
    }

    // Entries read to find maxima since the last call.
    pub(crate) fn take_read(&mut self) -> u64 {
        self.maxima.take_read()
    }

    // Entries the elimination steps read or wrote since the last call.
    pub(crate) fn take_eliminated(&mut self) -> u64 {
        self.step.take_eliminated()
    }

    // Takes a line the search found no acceptable pivot in out of its bucket.
    pub(crate) fn park_row(&mut self, row: slot::Row) -> Result<(), session::InvariantError> {
        self.counts.park_row(row)
    }

    pub(crate) fn park_column(
        &mut self,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.counts.park_column(position)
    }

    pub(crate) fn acceptable(value: f64, max: f64, threshold: f64) -> bool {
        value.abs() >= policy::LU_PIVOT_ABSOLUTE && value.abs() >= threshold * max
    }

    // Retires an eliminated row/position pair without touching the sparse submatrix buffers
    // during dense trailing-block elimination.
    pub(crate) fn retire_line(
        &mut self,
        row: slot::Row,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.live.retire(row, position)?;
        self.counts.retire(row, position)
    }

    // Returns the rows looked at to bring parked rows back.
    pub(crate) fn eliminate(
        &mut self,
        row: slot::Row,
        position: slot::Position,
        upper: &mut upper::Upper,
        lower: &mut eta::Etas,
        workspace: &mut submatrix::Workspace,
    ) -> Result<u64, session::InvariantError> {
        self.step.run(
            &mut self.matrix,
            &mut self.maxima,
            submatrix::Pivot { row, position },
            submatrix::Factors { upper, lower },
            workspace,
        )?;
        #[cfg(test)]
        assert!(self.matrix.linked(self.live.size()));
        self.live.retire(row, position)?;
        self.counts.retire(row, position)?;
        self.counts.refresh(&self.step, &self.matrix, &self.maxima)
    }

    // Prepass elimination helpers: singletons before Markowitz never read `Counts`, which is built
    // once from remaining live lines right before `Kernel::run`.
    pub(crate) fn eliminate_column_singleton(
        &mut self,
        row: slot::Row,
        position: slot::Position,
        pivot: f64,
        upper: &mut upper::Upper,
    ) -> Result<(), session::InvariantError> {
        self.step.run_column_singleton(
            &mut self.matrix,
            &mut self.maxima,
            submatrix::Pivot { row, position },
            pivot,
            upper,
        )?;
        #[cfg(test)]
        assert!(self.matrix.linked(self.live.size()));
        self.live.retire(row, position)?;
        self.counts.retire(row, position)?;
        self.counts
            .refresh(&self.step, &self.matrix, &self.maxima)?;
        Ok(())
    }

    pub(crate) fn eliminate_row_singleton(
        &mut self,
        row: slot::Row,
        position: slot::Position,
        pivot: f64,
        upper: &mut upper::Upper,
        lower: &mut eta::Etas,
    ) -> Result<(), session::InvariantError> {
        self.step.run_row_singleton(
            &mut self.matrix,
            submatrix::Pivot { row, position },
            pivot,
            submatrix::Factors { upper, lower },
        )?;
        #[cfg(test)]
        assert!(self.matrix.linked(self.live.size()));
        self.live.retire(row, position)?;
        self.counts.retire(row, position)?;
        self.counts
            .refresh(&self.step, &self.matrix, &self.maxima)?;
        Ok(())
    }
}

// The live rows and positions bucketed by how many active entries each has. A line the
// Markowitz search found no acceptable pivot in leaves its bucket until something that decides
// acceptability changes: its own entries, or for a row the maximum of one of its columns, which
// matters only when it may have fallen.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Counts {
    rows: Buckets<slot::Row>,
    columns: Buckets<slot::Position>,
    parked: Parked,
}

impl Counts {
    fn new() -> Counts {
        Counts {
            rows: Buckets::new(),
            columns: Buckets::new(),
            parked: Parked::new(),
        }
    }

    fn reset(&mut self, size: u32) {
        self.rows.reset(size, size);
        self.columns.reset(size, size);
        self.parked.reset(size);
    }

    fn rows(&self) -> &Buckets<slot::Row> {
        &self.rows
    }

    fn columns(&self) -> &Buckets<slot::Position> {
        &self.columns
    }

    fn advance_smallest(&mut self, next: u32) {
        self.rows.advance_smallest(next);
        self.columns.advance_smallest(next);
    }

    fn sort(
        &mut self,
        live: &Live,
        matrix: &submatrix::Submatrix,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: "counts::sort" };

        for row in live.rows() {
            self.rows.set(row, matrix.row_length(row).ok_or(missing)?)?;
        }
        for position in live.columns() {
            self.columns
                .set(position, matrix.column_length(position).ok_or(missing)?)?;
        }
        Ok(())
    }

    fn retire(
        &mut self,
        row: slot::Row,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.parked.release(row)?;
        self.rows.remove(row)?;
        self.columns.remove(position)
    }

    fn park_row(&mut self, row: slot::Row) -> Result<(), session::InvariantError> {
        self.rows.remove(row)?;
        self.parked.park(row)
    }

    // A column's acceptable pivots depend on its own entries alone, so only a step that touches
    // it brings it back.
    fn park_column(&mut self, position: slot::Position) -> Result<(), session::InvariantError> {
        self.columns.remove(position)
    }

    // Re-buckets what the latest elimination step changed, and every parked row with an entry in
    // a column whose maximum may have fallen. Returns the rows looked at for parked ones.
    fn refresh(
        &mut self,
        step: &submatrix::Step,
        matrix: &submatrix::Submatrix,
        maxima: &submatrix::Maxima,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: "counts::refresh",
        };

        for &position in step.touched_columns() {
            self.columns
                .set(position, matrix.column_length(position).ok_or(missing)?)?;
        }
        for &row in step.touched_rows() {
            self.parked.release(row)?;
            self.rows.set(row, matrix.row_length(row).ok_or(missing)?)?;
        }

        if !self.parked.any() {
            return Ok(0);
        }

        let mut looked: u64 = 0;
        for &position in step.touched_columns() {
            if maxima.known(position).is_some() {
                continue;
            }
            let rows = matrix.column(position).ok_or(missing)?;

            looked = looked.saturating_add(rows.len() as u64);
            for &(row, _) in rows {
                if self.parked.release(row)? == Parking::Parked {
                    self.rows.set(row, matrix.row_length(row).ok_or(missing)?)?;
                }
            }
        }
        Ok(looked)
    }
}

// Which rows and positions are still in the active submatrix, and how many pivots remain.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Live {
    rows: index::Vec<slot::Row, Liveness>,
    columns: index::Vec<slot::Position, Liveness>,
    remaining: u32,
}

impl Live {
    fn new() -> Live {
        Live {
            rows: index::Vec::new(),
            columns: index::Vec::new(),
            remaining: 0,
        }
    }

    fn reset(&mut self, size: u32) {
        self.rows.fill(size, Liveness::Out);
        self.columns.fill(size, Liveness::Out);
        self.remaining = 0;
    }

    fn activate(
        &mut self,
        row: slot::Row,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.mark(row, position, Liveness::Live)?;
        self.remaining += 1;
        Ok(())
    }

    fn retire(
        &mut self,
        row: slot::Row,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.mark(row, position, Liveness::Out)?;
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(session::InvariantError { at: "live::retire" })?;
        Ok(())
    }

    #[cfg(test)]
    fn size(&self) -> u32 {
        self.rows.count()
    }

    fn remaining(&self) -> u32 {
        self.remaining
    }

    fn row(&self, row: slot::Row) -> Liveness {
        self.rows.get(row).copied().unwrap_or(Liveness::Out)
    }

    fn column(&self, position: slot::Position) -> Liveness {
        self.columns.get(position).copied().unwrap_or(Liveness::Out)
    }

    fn rows(&self) -> impl Iterator<Item = slot::Row> + '_ {
        self.rows
            .iter()
            .filter(|&(_, &liveness)| liveness == Liveness::Live)
            .map(|(row, _)| row)
    }

    fn columns(&self) -> impl Iterator<Item = slot::Position> + '_ {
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
        let missing = session::InvariantError { at: "live::mark" };

        *self.rows.get_mut(row).ok_or(missing)? = liveness;
        *self.columns.get_mut(position).ok_or(missing)? = liveness;
        Ok(())
    }
}

// Whether a row or basis position is still part of the active submatrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Liveness {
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

    fn any(&self) -> bool {
        self.count > 0
    }

    fn park(&mut self, row: slot::Row) -> Result<(), session::InvariantError> {
        let parking = self
            .rows
            .get_mut(row)
            .ok_or(session::InvariantError { at: "parked::park" })?;

        if *parking == Parking::Bucketed {
            *parking = Parking::Parked;
            self.count += 1;
        }
        Ok(())
    }

    // Returns where the row was.
    fn release(&mut self, row: slot::Row) -> Result<Parking, session::InvariantError> {
        let parking = self.rows.get_mut(row).ok_or(session::InvariantError {
            at: "parked::release",
        })?;
        let previous = std::mem::replace(parking, Parking::Bucketed);

        if previous == Parking::Parked {
            self.count = self.count.saturating_sub(1);
        }
        Ok(previous)
    }
}

// Whether a live row waits in its count bucket for the Markowitz search, or is set aside because
// none of its entries passed the threshold test and none has changed since.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Parking {
    Bucketed,
    Parked,
}
