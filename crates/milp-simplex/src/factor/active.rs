//! Active submatrix liveness, count bucketing, and line parking.
//!
//! Parks rows and columns with no acceptable pivot until an elimination step changes their entries or lowers a column's maximum, and tracks active min/max bucket bounds.
//!
//! # References
//!
//! - I. S. Duff, A. M. Erisman, J. K. Reid (1986). Direct Methods for Sparse Matrices. Oxford University Press (Clarendon Press), Oxford.
//! - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.

use crate::factor::{eta, upper};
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

/// Growable per-line entry arena with spare slots and automatic compaction, because factorisation and updates reuse line storage across pivots.
pub(super) mod arena {
    use crate::{index, session};

    const MINIMUM_CAPACITY: u32 = 4;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct Span {
        start: u32,
        length: u32,
        capacity: u32,
    }

    fn line_bounds<I: index::Key>(spans: &index::Vec<I, Span>, line: I) -> Option<(usize, usize)> {
        let span = spans.get(line)?;
        let begin = span.start as usize;

        Some((begin, begin + span.length as usize))
    }

    fn next_capacity(old: u32) -> u32 {
        old.saturating_mul(2).max(MINIMUM_CAPACITY)
    }

    // Growable per-line entry storage with spare slots and automatic compaction.
    #[derive(Debug, PartialEq)]
    pub(crate) struct Arena<I, E> {
        spans: index::Vec<I, Span>,
        entries: Vec<E>,
        scratch: Vec<E>,
        reserved: usize,
    }

    impl<I: index::Key, E: Copy> Arena<I, E> {
        pub(crate) fn new() -> Arena<I, E> {
            Arena {
                spans: index::Vec::new(),
                entries: Vec::new(),
                scratch: Vec::new(),
                reserved: 0,
            }
        }

        pub(crate) fn reset(&mut self, lines: u32) {
            self.spans.fill(lines, Span::default());
            self.entries.clear();
            self.reserved = 0;
        }

        pub(crate) fn line(&self, line: I) -> Option<&[E]> {
            let (begin, end) = self.bounds(line)?;

            self.entries.get(begin..end)
        }

        pub(crate) fn line_mut(&mut self, line: I) -> Option<&mut [E]> {
            let (begin, end) = self.bounds(line)?;

            self.entries.get_mut(begin..end)
        }

        pub(crate) fn length(&self, line: I) -> Option<u32> {
            self.spans.get(line).map(|span| span.length)
        }

        pub(crate) fn clear(&mut self, line: I) -> Result<(), session::InvariantError> {
            let span = self
                .spans
                .get_mut(line)
                .ok_or(session::InvariantError { at: "arena::clear" })?;

            span.length = 0;
            Ok(())
        }

        pub(crate) fn push(&mut self, line: I, entry: E) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError { at: "arena::push" };
            let span = *self.spans.get(line).ok_or(missing)?;

            if span.length == span.capacity {
                self.relocate(line, entry)?;
            }

            let span = self.spans.get_mut(line).ok_or(missing)?;
            let start = span.start as usize;
            let length = span.length as usize;
            *self.entries.get_mut(start + length).ok_or(missing)? = entry;
            span.length += 1;
            Ok(())
        }

        // Swaps the entry in `slot` with the line's last entry and drops it.
        pub(crate) fn remove_at(
            &mut self,
            line: I,
            slot: u32,
        ) -> Result<E, session::InvariantError> {
            let missing = session::InvariantError {
                at: "arena::remove",
            };
            let span = self.spans.get_mut(line).ok_or(missing)?;
            let begin = span.start as usize;
            let length = span.length as usize;
            let last = length.checked_sub(1).ok_or(missing)?;
            if slot as usize > last {
                return Err(missing);
            }
            let entries = self.entries.get_mut(begin..begin + length).ok_or(missing)?;
            entries.swap(slot as usize, last);
            let removed = *entries.get(last).ok_or(missing)?;
            span.length -= 1;
            Ok(removed)
        }

        fn bounds(&self, line: I) -> Option<(usize, usize)> {
            line_bounds(&self.spans, line)
        }

        fn relocate(&mut self, line: I, filler: E) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "arena::relocate",
            };
            let old = self.spans.get(line).ok_or(missing)?.capacity;
            let capacity = next_capacity(old);

            if self.entries.len() + capacity as usize > 2 * self.reserved + 1024 {
                self.compact(filler)?;
            }

            let (begin, end) = self.bounds(line).ok_or(missing)?;
            let start = self.entries.len();
            self.entries.extend_from_within(begin..end);
            self.entries.resize(start + capacity as usize, filler);

            let span = self.spans.get_mut(line).ok_or(missing)?;
            span.start = u32::try_from(start).map_err(|_| missing)?;
            span.capacity = capacity;
            self.reserved = self
                .reserved
                .checked_add(capacity as usize)
                .and_then(|reserved| reserved.checked_sub(old as usize))
                .ok_or(missing)?;
            Ok(())
        }

        fn compact(&mut self, filler: E) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "arena::compact",
            };

            self.scratch.clear();
            self.scratch.reserve(self.reserved);
            for span in self.spans.values_mut() {
                let begin = span.start as usize;
                let live = self
                    .entries
                    .get(begin..begin + span.length as usize)
                    .ok_or(missing)?;

                span.start = u32::try_from(self.scratch.len()).map_err(|_| missing)?;
                self.scratch.extend_from_slice(live);
                let spare = span.capacity.checked_sub(span.length).ok_or(missing)?;
                self.scratch
                    .resize(self.scratch.len() + spare as usize, filler);
            }

            std::mem::swap(&mut self.entries, &mut self.scratch);
            self.scratch.clear();
            self.reserved = self.entries.len();
            Ok(())
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl<I, E: Clone> Clone for Arena<I, E> {
        fn clone(&self) -> Arena<I, E> {
            Arena {
                spans: self.spans.clone(),
                entries: self.entries.clone(),
                scratch: self.scratch.clone(),
                reserved: self.reserved,
            }
        }

        fn clone_from(&mut self, source: &Arena<I, E>) {
            self.spans.clone_from(&source.spans);
            self.entries.clone_from(&source.entries);
            self.scratch.clone_from(&source.scratch);
            self.reserved = source.reserved;
        }
    }

    // Growable per-line paired key/value storage with spare slots and automatic compaction.
    #[derive(Debug, PartialEq)]
    pub(crate) struct Paired<I, K, V> {
        spans: index::Vec<I, Span>,
        keys: Vec<K>,
        values: Vec<V>,
        twins: Vec<u32>,
        scratch_keys: Vec<K>,
        scratch_values: Vec<V>,
        scratch_twins: Vec<u32>,
        reserved: usize,
    }

    impl<I: index::Key, K: Copy, V: Copy> Paired<I, K, V> {
        pub(crate) fn new() -> Paired<I, K, V> {
            Paired {
                spans: index::Vec::new(),
                keys: Vec::new(),
                values: Vec::new(),
                twins: Vec::new(),
                scratch_keys: Vec::new(),
                scratch_values: Vec::new(),
                scratch_twins: Vec::new(),
                reserved: 0,
            }
        }

        pub(crate) fn reset(&mut self, lines: u32) {
            self.spans.fill(lines, Span::default());
            self.keys.clear();
            self.values.clear();
            self.twins.clear();
            self.reserved = 0;
        }

        #[inline]
        pub(crate) fn line(&self, line: I) -> Option<(&[K], &[V])> {
            let (begin, end) = line_bounds(&self.spans, line)?;

            Some((self.keys.get(begin..end)?, self.values.get(begin..end)?))
        }

        #[inline]
        pub(crate) fn keys(&self, line: I) -> Option<&[K]> {
            let (begin, end) = line_bounds(&self.spans, line)?;

            self.keys.get(begin..end)
        }

        pub(crate) fn length(&self, line: I) -> Option<u32> {
            self.spans.get(line).map(|span| span.length)
        }

        pub(crate) fn clear(&mut self, line: I) -> Result<(), session::InvariantError> {
            let span = self
                .spans
                .get_mut(line)
                .ok_or(session::InvariantError { at: "arena::clear" })?;

            span.length = 0;
            Ok(())
        }

        #[inline]
        pub(crate) fn key_twin_at(&self, line: I, slot: usize) -> Option<(K, u32)> {
            let span = self.spans.get(line)?;
            if slot >= span.length as usize {
                return None;
            }
            let idx = span.start as usize + slot;
            Some((*self.keys.get(idx)?, *self.twins.get(idx)?))
        }

        #[inline]
        pub(crate) fn set_twin_at(
            &mut self,
            line: I,
            slot: u32,
            twin: u32,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "arena::set_twin_at",
            };
            let span = self.spans.get(line).ok_or(missing)?;
            if slot >= span.length {
                return Err(missing);
            }
            let idx = span.start as usize + usize::try_from(slot).map_err(|_| missing)?;
            *self.twins.get_mut(idx).ok_or(missing)? = twin;
            Ok(())
        }

        pub(crate) fn push_twin(
            &mut self,
            line: I,
            key: K,
            value: V,
            twin: u32,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError { at: "arena::push" };
            let span = *self.spans.get(line).ok_or(missing)?;

            if span.length == span.capacity {
                self.relocate(line, (key, value))?;
            }

            let span = self.spans.get_mut(line).ok_or(missing)?;
            let start = span.start as usize;
            let length = span.length as usize;
            *self.keys.get_mut(start + length).ok_or(missing)? = key;
            *self.values.get_mut(start + length).ok_or(missing)? = value;
            *self.twins.get_mut(start + length).ok_or(missing)? = twin;
            span.length += 1;
            Ok(())
        }

        pub(crate) fn swap_remove_at(
            &mut self,
            line: I,
            slot: u32,
        ) -> Result<Option<(K, u32)>, session::InvariantError> {
            let missing = session::InvariantError {
                at: "arena::remove",
            };
            let span = self.spans.get_mut(line).ok_or(missing)?;
            let begin = span.start as usize;
            let length = span.length as usize;
            let idx = usize::try_from(slot).map_err(|_| missing)?;
            if idx >= length {
                return Err(missing);
            }
            let last = length - 1;
            span.length -= 1;
            if idx == last {
                return Ok(None);
            }
            self.keys
                .get_mut(begin..begin + length)
                .ok_or(missing)?
                .swap(idx, last);
            self.values
                .get_mut(begin..begin + length)
                .ok_or(missing)?
                .swap(idx, last);
            self.twins
                .get_mut(begin..begin + length)
                .ok_or(missing)?
                .swap(idx, last);
            let moved_key = *self.keys.get(begin + idx).ok_or(missing)?;
            let moved_twin = *self.twins.get(begin + idx).ok_or(missing)?;
            Ok(Some((moved_key, moved_twin)))
        }

        fn relocate(&mut self, line: I, filler: (K, V)) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "arena::relocate",
            };
            let old = self.spans.get(line).ok_or(missing)?.capacity;
            let capacity = next_capacity(old);

            if self.keys.len() + capacity as usize > 2 * self.reserved + 1024 {
                self.compact(filler)?;
            }

            let (begin, end) = line_bounds(&self.spans, line).ok_or(missing)?;
            let start = self.keys.len();
            self.keys.extend_from_within(begin..end);
            self.keys.resize(start + capacity as usize, filler.0);
            self.values.extend_from_within(begin..end);
            self.values.resize(start + capacity as usize, filler.1);
            self.twins.extend_from_within(begin..end);
            self.twins.resize(start + capacity as usize, 0);

            let span = self.spans.get_mut(line).ok_or(missing)?;
            span.start = u32::try_from(start).map_err(|_| missing)?;
            span.capacity = capacity;
            self.reserved = self
                .reserved
                .checked_add(capacity as usize)
                .and_then(|reserved| reserved.checked_sub(old as usize))
                .ok_or(missing)?;
            Ok(())
        }

        fn compact(&mut self, filler: (K, V)) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "arena::compact",
            };

            self.scratch_keys.clear();
            self.scratch_keys.reserve(self.reserved);
            self.scratch_values.clear();
            self.scratch_values.reserve(self.reserved);
            self.scratch_twins.clear();
            self.scratch_twins.reserve(self.reserved);
            for span in self.spans.values_mut() {
                let begin = span.start as usize;
                let end = begin + span.length as usize;
                let live_keys = self.keys.get(begin..end).ok_or(missing)?;
                let live_values = self.values.get(begin..end).ok_or(missing)?;
                let live_twins = self.twins.get(begin..end).ok_or(missing)?;

                span.start = u32::try_from(self.scratch_keys.len()).map_err(|_| missing)?;
                self.scratch_keys.extend_from_slice(live_keys);
                self.scratch_values.extend_from_slice(live_values);
                self.scratch_twins.extend_from_slice(live_twins);
                let spare = span.capacity.checked_sub(span.length).ok_or(missing)?;
                let new_len = self.scratch_keys.len() + spare as usize;
                self.scratch_keys.resize(new_len, filler.0);
                self.scratch_values.resize(new_len, filler.1);
                self.scratch_twins.resize(new_len, 0);
            }

            std::mem::swap(&mut self.keys, &mut self.scratch_keys);
            std::mem::swap(&mut self.values, &mut self.scratch_values);
            std::mem::swap(&mut self.twins, &mut self.scratch_twins);
            self.scratch_keys.clear();
            self.scratch_values.clear();
            self.scratch_twins.clear();
            self.reserved = self.keys.len();
            Ok(())
        }

        // Packs lines contiguously in `order` so sequential sweeps stream keys and values from cache,
        // leaving small spare capacity on non-empty lines so updates avoid immediate relocations.
        pub(crate) fn compact_ordered(
            &mut self,
            order: impl Iterator<Item = I>,
            filler: (K, V),
            spare: u32,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "arena::compact_ordered",
            };
            self.scratch_keys.clear();
            self.scratch_values.clear();
            self.scratch_twins.clear();
            let mut new_reserved = 0_usize;
            for line in order {
                let span = self.spans.get_mut(line).ok_or(missing)?;
                let length = span.length;
                if length == 0 {
                    span.start = 0;
                    span.capacity = 0;
                    continue;
                }
                let begin = span.start as usize;
                let end = begin + length as usize;
                let live_keys = self.keys.get(begin..end).ok_or(missing)?;
                let live_values = self.values.get(begin..end).ok_or(missing)?;
                let live_twins = self.twins.get(begin..end).ok_or(missing)?;
                let start = self.scratch_keys.len();
                span.start = u32::try_from(start).map_err(|_| missing)?;
                let cap = length.saturating_add(spare);
                span.capacity = cap;
                self.scratch_keys.extend_from_slice(live_keys);
                self.scratch_values.extend_from_slice(live_values);
                self.scratch_twins.extend_from_slice(live_twins);
                let new_len = start + cap as usize;
                self.scratch_keys.resize(new_len, filler.0);
                self.scratch_values.resize(new_len, filler.1);
                self.scratch_twins.resize(new_len, 0);
                new_reserved += cap as usize;
            }
            std::mem::swap(&mut self.keys, &mut self.scratch_keys);
            std::mem::swap(&mut self.values, &mut self.scratch_values);
            std::mem::swap(&mut self.twins, &mut self.scratch_twins);
            self.scratch_keys.clear();
            self.scratch_values.clear();
            self.scratch_twins.clear();
            self.reserved = new_reserved;
            Ok(())
        }
    }

    // Field by field, so that copying into an existing value reuses its buffers.
    impl<I, K: Clone, V: Clone> Clone for Paired<I, K, V> {
        fn clone(&self) -> Paired<I, K, V> {
            Paired {
                spans: self.spans.clone(),
                keys: self.keys.clone(),
                values: self.values.clone(),
                twins: self.twins.clone(),
                scratch_keys: self.scratch_keys.clone(),
                scratch_values: self.scratch_values.clone(),
                scratch_twins: self.scratch_twins.clone(),
                reserved: self.reserved,
            }
        }

        fn clone_from(&mut self, source: &Paired<I, K, V>) {
            self.spans.clone_from(&source.spans);
            self.keys.clone_from(&source.keys);
            self.values.clone_from(&source.values);
            self.twins.clone_from(&source.twins);
            self.scratch_keys.clone_from(&source.scratch_keys);
            self.scratch_values.clone_from(&source.scratch_values);
            self.scratch_twins.clone_from(&source.scratch_twins);
            self.reserved = source.reserved;
        }
    }
}

/// Active submatrix with twin-slot row/column storage and Gaussian elimination step.
///
/// Twin-slot links so both row and column unlinking and value reads proceed directly by slot without linear line searches; column maxima kept known across steps.
///
/// # References
///
/// - I. S. Duff, A. M. Erisman, J. K. Reid (1986). Direct Methods for Sparse Matrices. Oxford University Press (Clarendon Press), Oxford.
/// - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.
pub(super) mod submatrix {
    use crate::factor::active::arena;
    use crate::factor::{eta, upper};
    use crate::index::{self, Key as _};
    use crate::slot;
    use crate::{policy, session};

    // The active entries, stored by row with their values and by position as a pattern. Each entry
    // records the slot of its twin in the other line, so a position's values are read through its
    // pattern without searching the rows, however long they are. Removing an entry swaps the line's
    // last one into its slot, and the moved entry's twin is pointed at the new slot.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Submatrix {
        // (position, value, slot in the position's pattern)
        rows: arena::Arena<slot::Row, (slot::Position, f64, u32)>,
        // (row, slot in the row)
        columns: arena::Arena<slot::Position, (slot::Row, u32)>,
        nonzeros: u64,
    }

    // Each position's largest active magnitude, which the threshold test compares a pivot against.
    // An elimination step changes only the positions in its pivot row, and most of their changes
    // leave the maximum known: an entry below it may move anywhere up to it, and one that grows past
    // it becomes it. Only when the entry that held the maximum shrinks must the position be read
    // again. So a search that tests many rows sharing a long column reads that column rarely, and a
    // maximum that stays known cannot have fallen, so no parked row in it can have become
    // acceptable.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Maxima {
        columns: index::Vec<slot::Position, Maximum>,
        read: u64,
    }

    // One elimination step: the pivot's row moves to U, each row below it gets its L multiplier and
    // the rank-one update, every changed entry updates its position's maximum, and the work lists
    // record which rows and positions changed. The entries the steps read or wrote run on across
    // steps until taken: each row update's pivot-row entries and the row entries it remembered first,
    // and the pattern and row entries the unlinks searched. They are a measurement only, apart from
    // the pivot searches' scans that steer the refactorisation schedule.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Step {
        pivot_row: Vec<(slot::Position, f64, u32)>,
        pivot_column: Vec<(slot::Row, u32)>,
        fills: Vec<(slot::Position, f64)>,
        drops: Vec<(slot::Position, u32)>,
        touched_rows: Vec<slot::Row>,
        touched_columns: Vec<slot::Position>,
        eliminated: u64,
    }

    // Generation-marked slot table reused across elimination row updates.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Workspace {
        entries: Vec<(u32, u32)>,
        generation: u32,
    }

    impl Submatrix {
        pub(crate) fn new() -> Submatrix {
            Submatrix {
                rows: arena::Arena::new(),
                columns: arena::Arena::new(),
                nonzeros: 0,
            }
        }

        pub(crate) fn reset(&mut self, size: u32) {
            self.rows.reset(size);
            self.columns.reset(size);
            self.nonzeros = 0;
        }

        pub(crate) fn nonzeros(&self) -> u64 {
            self.nonzeros
        }

        pub(crate) fn insert(
            &mut self,
            row: slot::Row,
            position: slot::Position,
            value: f64,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "submatrix::insert",
            };
            let in_row = self.rows.length(row).ok_or(missing)?;
            let in_column = self.columns.length(position).ok_or(missing)?;

            self.rows.push(row, (position, value, in_column))?;
            self.columns.push(position, (row, in_row))?;
            self.nonzeros = self.nonzeros.saturating_add(1);
            Ok(())
        }

        pub(crate) fn row(&self, row: slot::Row) -> Option<&[(slot::Position, f64, u32)]> {
            self.rows.line(row)
        }

        pub(crate) fn column(&self, position: slot::Position) -> Option<&[(slot::Row, u32)]> {
            self.columns.line(position)
        }

        pub(crate) fn row_length(&self, row: slot::Row) -> Option<u32> {
            self.rows.length(row)
        }

        pub(crate) fn column_length(&self, position: slot::Position) -> Option<u32> {
            self.columns.length(position)
        }

        // The value at the end of one of the position's pattern entries. A link left stale would
        // otherwise read another position's value and steer the search by it unnoticed, so the read
        // checks that the row entry it lands on is the position's own.
        #[inline]
        pub(crate) fn at(
            &self,
            position: slot::Position,
            (row, slot): (slot::Row, u32),
        ) -> Option<f64> {
            let &(owner, value, _) = self.row(row)?.get(slot as usize)?;

            (owner == position).then_some(value)
        }

        #[inline]
        pub(crate) fn at_with_row_length(
            &self,
            position: slot::Position,
            (row, slot): (slot::Row, u32),
        ) -> Option<(f64, u32)> {
            let line = self.row(row)?;
            let &(owner, value, _) = line.get(slot as usize)?;
            let len = u32::try_from(line.len()).ok()?;

            (owner == position).then_some((value, len))
        }

        pub(crate) fn value(&self, row: slot::Row, position: slot::Position) -> Option<f64> {
            let &entry = self
                .column(position)?
                .iter()
                .find(|&&(entry, _)| entry == row)?;

            self.at(position, entry)
        }

        // Whether every entry of every line points at its twin, which points back, and the tracked
        // nonzero count matches the sum of row lengths.
        #[cfg(test)]
        pub(crate) fn linked(&self, size: u32) -> bool {
            let mut counted = 0_u64;
            let links_ok = (0..size).all(|line| {
                let (row, position) = (slot::Row::from_slot(line), slot::Position::from_slot(line));

                self.row(row).is_some_and(|entries| {
                    counted = counted.saturating_add(entries.len() as u64);
                    (0_u32..).zip(entries).all(|(slot, &(position, _, twin))| {
                        self.column(position)
                            .and_then(|pattern| pattern.get(twin as usize))
                            .is_some_and(|&back| back == (row, slot))
                    })
                }) && self.column(position).is_some_and(|pattern| {
                    (0_u32..).zip(pattern).all(|(slot, &(row, twin))| {
                        self.row(row)
                            .and_then(|entries| entries.get(twin as usize))
                            .is_some_and(|&(back, _, at)| (back, at) == (position, slot))
                    })
                })
            });
            links_ok && counted == self.nonzeros
        }

        // The largest magnitude in the position, and how many entries finding it read.
        fn column_max(&self, position: slot::Position) -> Option<(f64, u64)> {
            let column = self.column(position)?;
            let max = column.iter().try_fold(0.0, |max: f64, &entry| {
                Some(max.max(self.at(position, entry)?.abs()))
            })?;

            Some((max, column.len() as u64))
        }

        // Removes the position's entry from the row's line only, returning its value, its slot in the
        // position's pattern, and the row entries the search for it read. The pattern entry left
        // behind must go before anything reads the position again.
        fn unlink_row(
            &mut self,
            row: slot::Row,
            position: slot::Position,
        ) -> Result<(f64, u32, u64), session::InvariantError> {
            let missing = session::InvariantError {
                at: "submatrix::unlink_row",
            };
            let slot = self
                .row(row)
                .and_then(|line| line.iter().position(|&(entry, _, _)| entry == position))
                .ok_or(missing)?;
            let (value, in_column) =
                self.unlink_row_at(row, u32::try_from(slot).map_err(|_| missing)?, position)?;

            Ok((value, in_column, (slot as u64).saturating_add(1)))
        }

        // The same, with the entry's slot in the row already known from the position's pattern, so
        // the row is not searched. A slot that holds another position's entry is an invariant error.
        fn unlink_row_at(
            &mut self,
            row: slot::Row,
            slot: u32,
            position: slot::Position,
        ) -> Result<(f64, u32), session::InvariantError> {
            let missing = session::InvariantError {
                at: "submatrix::unlink_row",
            };
            let &(owner, _, _) = self
                .row(row)
                .and_then(|line| line.get(slot as usize))
                .ok_or(missing)?;
            if owner != position {
                return Err(missing);
            }
            let (_, value, in_column) = self.rows.remove_at(row, slot)?;
            self.nonzeros = self.nonzeros.saturating_sub(1);

            if let Some(&(moved, _, twin)) = self.row(row).and_then(|line| line.get(slot as usize))
            {
                let (_, back) = self
                    .columns
                    .line_mut(moved)
                    .and_then(|line| line.get_mut(twin as usize))
                    .ok_or(missing)?;
                *back = slot;
            }
            Ok((value, in_column))
        }

        // Removes the row at `slot` from the position's pattern without searching. A slot that holds
        // another row's entry is an invariant error.
        fn unlink_column_at(
            &mut self,
            position: slot::Position,
            slot: u32,
            row: slot::Row,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "submatrix::unlink_column",
            };
            let &(owner, _) = self
                .column(position)
                .and_then(|line| line.get(slot as usize))
                .ok_or(missing)?;
            if owner != row {
                return Err(missing);
            }
            self.columns.remove_at(position, slot)?;

            if let Some(&(moved, twin)) = self
                .column(position)
                .and_then(|line| line.get(slot as usize))
            {
                let (_, _, back) = self
                    .rows
                    .line_mut(moved)
                    .and_then(|line| line.get_mut(twin as usize))
                    .ok_or(missing)?;
                *back = slot;
            }
            Ok(())
        }

        fn clear(
            &mut self,
            row: slot::Row,
            position: slot::Position,
        ) -> Result<(), session::InvariantError> {
            let dropped = u64::from(self.rows.length(row).unwrap_or(0));
            self.nonzeros = self.nonzeros.saturating_sub(dropped);
            self.rows.clear(row)?;
            self.columns.clear(position)
        }
    }

    impl Maxima {
        pub(crate) fn new() -> Maxima {
            Maxima {
                columns: index::Vec::new(),
                read: 0,
            }
        }

        pub(crate) fn reset(&mut self, size: u32) {
            self.columns.fill(size, Maximum::Stale);
        }

        // Reads the position's entries only when no step has left its maximum known.
        pub(crate) fn know(
            &mut self,
            position: slot::Position,
            matrix: &Submatrix,
        ) -> Result<f64, session::InvariantError> {
            let missing = session::InvariantError { at: "maxima::know" };
            let maximum = self.columns.get_mut(position).ok_or(missing)?;

            if let Maximum::Known(value) = *maximum {
                return Ok(value);
            }
            let (value, read) = matrix.column_max(position).ok_or(missing)?;

            *maximum = Maximum::Known(value);
            self.read = self.read.saturating_add(read);
            Ok(value)
        }

        pub(crate) fn known(&self, position: slot::Position) -> Option<f64> {
            match self.columns.get(position)? {
                Maximum::Known(value) => Some(*value),
                Maximum::Stale => None,
            }
        }

        // Entries read to find maxima since the last call.
        pub(crate) fn take_read(&mut self) -> u64 {
            std::mem::take(&mut self.read)
        }

        // One entry of the position went from `old` to `new`; zero stands for an entry that is
        // absent before or after.
        #[inline]
        fn change(
            &mut self,
            position: slot::Position,
            old: f64,
            new: f64,
        ) -> Result<(), session::InvariantError> {
            let maximum = self
                .columns
                .get_mut(position)
                .ok_or(session::InvariantError {
                    at: "maxima::change",
                })?;
            let Maximum::Known(value) = *maximum else {
                return Ok(());
            };
            let (old, new) = (old.abs(), new.abs());
            if old < value {
                if new > value || new.is_nan() {
                    *maximum = Maximum::Known(new);
                }
            } else if new >= old {
                *maximum = Maximum::Known(new);
            } else {
                *maximum = Maximum::Stale;
            }
            Ok(())
        }
    }

    // The row and column position chosen as the pivot of one elimination step.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Pivot {
        pub(crate) row: slot::Row,
        pub(crate) position: slot::Position,
    }

    // The triangular factors appended to during one elimination step.
    pub(crate) struct Factors<'a> {
        pub(crate) upper: &'a mut upper::Upper,
        pub(crate) lower: &'a mut eta::Etas,
    }

    impl Step {
        pub(crate) fn new() -> Step {
            Step {
                pivot_row: Vec::new(),
                pivot_column: Vec::new(),
                fills: Vec::new(),
                drops: Vec::new(),
                touched_rows: Vec::new(),
                touched_columns: Vec::new(),
                eliminated: 0,
            }
        }

        // The entries the steps read or wrote since the last call.
        pub(crate) fn take_eliminated(&mut self) -> u64 {
            std::mem::take(&mut self.eliminated)
        }

        pub(crate) fn touched_rows(&self) -> &[slot::Row] {
            &self.touched_rows
        }

        pub(crate) fn touched_columns(&self) -> &[slot::Position] {
            &self.touched_columns
        }

        pub(crate) fn run(
            &mut self,
            matrix: &mut Submatrix,
            maxima: &mut Maxima,
            pivot_cell: Pivot,
            factors: Factors<'_>,
            workspace: &mut Workspace,
        ) -> Result<(), session::InvariantError> {
            let Pivot { row, position } = pivot_cell;
            let Factors { upper, lower } = factors;
            let missing = session::InvariantError { at: "step::run" };
            let pivot = matrix.value(row, position).ok_or(missing)?;

            self.touched_rows.clear();
            self.touched_columns.clear();
            self.pivot_row.clear();
            self.pivot_row.extend(
                matrix
                    .row(row)
                    .ok_or(missing)?
                    .iter()
                    .filter(|&&(entry, _, _)| entry != position)
                    .copied(),
            );
            self.pivot_column.clear();
            self.pivot_column.extend(
                matrix
                    .column(position)
                    .ok_or(missing)?
                    .iter()
                    .filter(|&&(entry, _)| entry != row)
                    .copied(),
            );

            upper.pivot(row, position, pivot)?;
            for &(after, value, slot) in &self.pivot_row {
                upper.push(row, after, value)?;
                matrix.unlink_column_at(after, slot, row)?;
                maxima.change(after, value, 0.0)?;
                self.touched_columns.push(after);
            }

            let pivot_column = std::mem::take(&mut self.pivot_column);
            let has_pivot_row = !self.pivot_row.is_empty();
            for &(below, slot) in &pivot_column {
                let (entry, _) = matrix.unlink_row_at(below, slot, position)?;
                let multiplier = entry / pivot;
                lower.push(below, multiplier);
                if has_pivot_row {
                    self.update(matrix, maxima, below, multiplier, workspace)?;
                }
                self.touched_rows.push(below);
            }
            self.pivot_column = pivot_column;
            lower.finish(row)?;

            matrix.clear(row, position)
        }

        pub(crate) fn run_column_singleton(
            &mut self,
            matrix: &mut Submatrix,
            maxima: &mut Maxima,
            pivot_cell: Pivot,
            pivot: f64,
            upper: &mut upper::Upper,
        ) -> Result<(), session::InvariantError> {
            let Pivot { row, position } = pivot_cell;
            let missing = session::InvariantError {
                at: "step::run_column_singleton",
            };

            self.touched_rows.clear();
            self.touched_columns.clear();
            upper.pivot(row, position, pivot)?;

            let row_len = matrix.row_length(row).ok_or(missing)?;
            if row_len > 1 {
                self.pivot_row.clear();
                self.pivot_row.extend(
                    matrix
                        .row(row)
                        .ok_or(missing)?
                        .iter()
                        .filter(|&&(entry, _, _)| entry != position)
                        .copied(),
                );
                for &(after, value, slot) in &self.pivot_row {
                    upper.push(row, after, value)?;
                    matrix.unlink_column_at(after, slot, row)?;
                    maxima.change(after, value, 0.0)?;
                    self.touched_columns.push(after);
                }
            }

            matrix.clear(row, position)
        }

        pub(crate) fn run_row_singleton(
            &mut self,
            matrix: &mut Submatrix,
            pivot_cell: Pivot,
            pivot: f64,
            factors: Factors<'_>,
        ) -> Result<(), session::InvariantError> {
            let Pivot { row, position } = pivot_cell;
            let Factors { upper, lower } = factors;
            let missing = session::InvariantError {
                at: "step::run_row_singleton",
            };

            self.touched_rows.clear();
            self.touched_columns.clear();
            upper.pivot(row, position, pivot)?;

            let col_len = matrix.column_length(position).ok_or(missing)?;
            if col_len > 1 {
                self.pivot_column.clear();
                self.pivot_column.extend(
                    matrix
                        .column(position)
                        .ok_or(missing)?
                        .iter()
                        .filter(|&&(entry, _)| entry != row)
                        .copied(),
                );
                for &(below, slot) in &self.pivot_column {
                    let (entry, _) = matrix.unlink_row_at(below, slot, position)?;
                    lower.push(below, entry / pivot);
                    self.touched_rows.push(below);
                }
                lower.finish(row)?;
            }

            matrix.clear(row, position)
        }

        // Row `below` −= multiplier · pivot row, dropping entries that cancel to zero.
        fn update(
            &mut self,
            matrix: &mut Submatrix,
            maxima: &mut Maxima,
            below: slot::Row,
            multiplier: f64,
            workspace: &mut Workspace,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError { at: "step::update" };
            // A pivot row with no entry beyond the pivot changes no row below it; most of a nearly
            // slack basis's rows pivot so, and their rows below can be long.
            if self.pivot_row.is_empty() {
                return Ok(());
            }

            workspace.begin();
            let entries = matrix.row(below).ok_or(missing)?;
            for (slot, &(entry, _, _)) in (0_u32..).zip(entries) {
                workspace.remember(entry.slot(), slot);
            }
            self.eliminated = self
                .eliminated
                .saturating_add(entries.len() as u64)
                .saturating_add(self.pivot_row.len() as u64);

            self.drops.clear();
            self.fills.clear();
            {
                let row_line = matrix.rows.line_mut(below).ok_or(missing)?;
                for &(after, value, _) in &self.pivot_row {
                    let change = -multiplier * value;

                    match workspace.recall(after.slot()) {
                        Some(slot) => {
                            let (_, entry, _) = row_line.get_mut(slot as usize).ok_or(missing)?;
                            let old = *entry;
                            let new = old + change;
                            *entry = new;

                            maxima.change(after, old, new)?;
                            if new.abs() < policy::ZERO {
                                self.drops.push((after, slot));
                            }
                        }
                        None if change.abs() >= policy::ZERO => {
                            self.fills.push((after, change));
                        }
                        None => {}
                    }
                }
            }
            for &(after, change) in &self.fills {
                matrix.insert(below, after, change)?;
                maxima.change(after, 0.0, change)?;
            }

            for &(after, slot) in &self.drops {
                let direct = matrix
                    .row(below)
                    .and_then(|line| line.get(slot as usize))
                    .is_some_and(|&(entry, _, _)| entry == after);
                let (_, in_column, in_row) = if direct {
                    let (_, in_column) = matrix.unlink_row_at(below, slot, after)?;
                    (0.0, in_column, 1_u64)
                } else {
                    matrix.unlink_row(below, after)?
                };
                matrix.unlink_column_at(after, in_column, below)?;
                self.eliminated = self.eliminated.saturating_add(in_row);
            }
            Ok(())
        }
    }

    impl Workspace {
        pub(crate) fn new() -> Workspace {
            Workspace {
                entries: Vec::new(),
                generation: 0,
            }
        }

        pub(crate) fn reset(&mut self, size: u32) {
            self.entries.clear();
            self.entries.resize(size as usize, (0, 0));
            self.generation = 0;
        }

        fn begin(&mut self) {
            match self.generation.checked_add(1) {
                Some(generation) => self.generation = generation,
                None => {
                    self.entries.fill((0, 0));
                    self.generation = 1;
                }
            }
        }

        #[inline]
        fn remember(&mut self, key: usize, value: u32) {
            if let Some(entry) = self.entries.get_mut(key) {
                *entry = (self.generation, value);
            }
        }

        #[inline]
        fn recall(&self, key: usize) -> Option<u32> {
            let &(mark, slot) = self.entries.get(key)?;

            (mark == self.generation).then_some(slot)
        }
    }

    // A position's largest active magnitude, once read, until a step changes the position's entries.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Maximum {
        Stale,
        Known(f64),
    }

    #[cfg(test)]
    mod tests {
        use crate::index::Key as _;
        use crate::{session, slot};

        fn unlink_column(
            matrix: &mut super::Submatrix,
            position: slot::Position,
            row: slot::Row,
        ) -> Result<u64, session::InvariantError> {
            let missing = session::InvariantError {
                at: "submatrix::unlink_column",
            };
            let slot = matrix
                .column(position)
                .and_then(|line| line.iter().position(|&(entry, _)| entry == row))
                .ok_or(missing)?;
            matrix.unlink_column_at(position, u32::try_from(slot).map_err(|_| missing)?, row)?;
            Ok((slot as u64).saturating_add(1))
        }

        fn filled() -> super::Submatrix {
            let mut matrix = super::Submatrix::new();
            matrix.reset(4);
            for (row, position, value) in [
                (0, 1, 2.0),
                (2, 1, 3.0),
                (0, 0, 1.0),
                (2, 3, 4.0),
                (0, 3, 5.0),
            ] {
                matrix
                    .insert(
                        slot::Row::from_slot(row),
                        slot::Position::from_slot(position),
                        value,
                    )
                    .unwrap();
            }
            matrix
        }

        // Unlinking a row's entry at the slot its position's pattern records leaves what the search by
        // position leaves, every twin still pointing back; a slot holding another position's entry is
        // refused.
        #[test]
        fn unlinking_at_the_patterns_slot_is_unlinking_by_search() {
            let (row, position) = (slot::Row::from_slot(0), slot::Position::from_slot(1));
            let mut searched = filled();
            let mut slotted = filled();
            let &(_, slot) = slotted
                .column(position)
                .unwrap()
                .iter()
                .find(|&&(entry, _)| entry == row)
                .unwrap();

            assert!(slotted.unlink_row_at(row, slot + 1, position).is_err());
            assert_eq!(
                searched.unlink_row(row, position).unwrap().0,
                slotted.unlink_row_at(row, slot, position).unwrap().0
            );
            assert_eq!(searched, slotted);
            for matrix in [&mut searched, &mut slotted] {
                unlink_column(matrix, position, row).unwrap();
                assert!(matrix.linked(4));
            }
            assert_eq!(searched, slotted);
        }

        #[test]
        fn unlinking_column_at_the_rows_slot_is_unlinking_by_search() {
            let (row, position) = (slot::Row::from_slot(0), slot::Position::from_slot(1));
            let mut searched = filled();
            let mut slotted = filled();
            let &(_, _, in_column) = slotted
                .row(row)
                .unwrap()
                .iter()
                .find(|&&(entry, _, _)| entry == position)
                .unwrap();

            assert!(
                slotted
                    .unlink_column_at(position, in_column + 1, row)
                    .is_err()
            );
            unlink_column(&mut searched, position, row).unwrap();
            slotted.unlink_column_at(position, in_column, row).unwrap();
            assert_eq!(searched, slotted);
            for matrix in [&mut searched, &mut slotted] {
                matrix.unlink_row(row, position).unwrap();
                assert!(matrix.linked(4));
            }
            assert_eq!(searched, slotted);
        }
    }
}
