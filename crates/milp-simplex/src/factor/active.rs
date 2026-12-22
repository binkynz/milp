//! Active submatrix liveness, count bucketing, and line parking.
//!
//! Parks rows and columns with no acceptable pivot until an elimination step changes their entries or lowers a column's maximum, and tracks active min/max bucket bounds.
//!
//! # References
//!
//! - I. S. Duff, A. M. Erisman, J. K. Reid (1986). Direct Methods for Sparse Matrices. Oxford University Press (Clarendon Press), Oxford.
//! - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.

use milp_core::index;

mod tracking;

use crate::factor::{eta, submatrix, upper};
use crate::slot;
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
        let missing = session::InvariantError { at: "bucket::set" };
        let count_idx = count as usize;
        if count_idx >= self.head.len() {
            return Err(missing);
        }
        let member_slot = u32::try_from(member.slot()).map_err(|_| missing)?;
        let count_slot = self.count.get_mut(member).ok_or(missing)?;
        let old_count = std::mem::replace(count_slot, count);
        let next_slot = self.next.get_mut(member).ok_or(missing)?;
        let prev_slot = self.previous.get_mut(member).ok_or(missing)?;

        if old_count != NONE {
            let old_next = *next_slot;
            let old_prev = *prev_slot;
            if old_prev != NONE {
                *self.next.get_mut(I::from_slot(old_prev)).ok_or(missing)? = old_next;
            } else {
                *self.head.get_mut(old_count as usize).ok_or(missing)? = old_next;
            }
            if old_next != NONE {
                *self
                    .previous
                    .get_mut(I::from_slot(old_next))
                    .ok_or(missing)? = old_prev;
            }
        }

        let head = self.head.get_mut(count_idx).ok_or(missing)?;
        let old_head = std::mem::replace(head, member_slot);
        if old_head != NONE {
            *self
                .previous
                .get_mut(I::from_slot(old_head))
                .ok_or(missing)? = member_slot;
        }
        *self.next.get_mut(member).ok_or(missing)? = old_head;
        *self.previous.get_mut(member).ok_or(missing)? = NONE;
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
    live: tracking::Live,
    counts: tracking::Counts,
    maxima: submatrix::Maxima,
    step: submatrix::Step,
}

impl Active {
    pub(crate) fn new() -> Active {
        Active {
            matrix: submatrix::Submatrix::new(),
            live: tracking::Live::new(),
            counts: tracking::Counts::new(),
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

    pub(crate) fn lay_out(
        &mut self,
        rows: &index::Vec<slot::Row, u32>,
        columns: &index::Vec<slot::Position, u32>,
    ) -> Result<(), session::InvariantError> {
        self.matrix.lay_out(rows, columns)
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
        self.live.row(row) == tracking::Liveness::Live
    }

    pub(crate) fn column_live(&self, position: slot::Position) -> bool {
        self.live.column(position) == tracking::Liveness::Live
    }

    pub(crate) fn live_rows(&self) -> impl Iterator<Item = slot::Row> + '_ {
        self.live.rows()
    }

    pub(crate) fn live_columns(&self) -> impl Iterator<Item = slot::Position> + '_ {
        self.live.columns()
    }

    pub(crate) fn row(&self, row: slot::Row) -> Option<&[(f64, slot::Position, u32)]> {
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

        for &(_, position, _) in self.matrix.row(row).ok_or(missing)? {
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
        self.live.retire(row, position)?;
        self.counts.retire(row, position)?;
        self.counts
            .refresh(&self.step, &self.matrix, &self.maxima)?;
        Ok(())
    }
}
