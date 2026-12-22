//! Active submatrix with twin-slot row/column storage and Gaussian elimination step.
//!
//! Twin-slot links so both row and column unlinking and value reads proceed directly by slot without linear line searches; column maxima kept known across steps.
//!
//! # References
//!
//! - I. S. Duff, A. M. Erisman, J. K. Reid (1986). Direct Methods for Sparse Matrices. Oxford University Press (Clarendon Press), Oxford.
//! - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.

mod step;

use milp_core::index::{self, Key as _};

use crate::factor::{arena, eta, upper};
use crate::{session, slot};

// The active entries, stored by row with their values and by position as a pattern. Each entry
// records the slot of its twin in the other line, so a position's values are read through its
// pattern without searching the rows, however long they are. Removing an entry swaps the line's
// last one into its slot, and the moved entry's twin is pointed at the new slot.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Submatrix {
    // (value, position, slot in the position's pattern) — ordered so `f64` sits first (16B, no padding).
    rows: arena::Arena<slot::Row, (f64, slot::Position, u32)>,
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
// Each position's largest active magnitude, stored as an 8-byte `f64` with `STALE_MAX` (`-1.0`)
// sentinel so the whole array fits in L1 cache. Magnitudes are always `>= 0.0` or `NaN`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Maxima {
    columns: index::Vec<slot::Position, f64>,
    read: u64,
}

const STALE_MAX: f64 = -1.0;

#[inline]
fn is_stale(value: f64) -> bool {
    value < 0.0
}

// One elimination step: the pivot's row moves to U, each row below it gets its L multiplier and
// the rank-one update, every changed entry updates its position's maximum, and the work lists
// record which rows and positions changed. The entries the steps read or wrote run on across
// steps until taken: each row update's pivot-row entries and the row entries it remembered first,
// and the pattern and row entries the unlinks searched. They are a measurement only, apart from
// the pivot searches' scans that steer the refactorisation schedule.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Step {
    pivot_row_pos: Vec<slot::Position>,
    pivot_row_val: Vec<f64>,
    pivot_row_slot: Vec<u32>,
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

    // Reserves each line's load up front, on an emptied submatrix.
    pub(crate) fn lay_out(
        &mut self,
        rows: &index::Vec<slot::Row, u32>,
        columns: &index::Vec<slot::Position, u32>,
    ) -> Result<(), session::InvariantError> {
        self.rows
            .lay_out(rows, (0.0, slot::Position::from_slot(0), 0))?;
        self.columns.lay_out(columns, (slot::Row::from_slot(0), 0))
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

        self.rows.push(row, (value, position, in_column))?;
        self.columns.push(position, (row, in_row))?;
        self.nonzeros = self.nonzeros.saturating_add(1);
        Ok(())
    }

    pub(crate) fn row(&self, row: slot::Row) -> Option<&[(f64, slot::Position, u32)]> {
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
        let &(value, owner, _) = self.row(row)?.get(slot as usize)?;

        (owner == position).then_some(value)
    }

    #[inline]
    pub(crate) fn at_with_row_length(
        &self,
        position: slot::Position,
        (row, slot): (slot::Row, u32),
    ) -> Option<(f64, u32)> {
        let line = self.row(row)?;
        let &(value, owner, _) = line.get(slot as usize)?;
        let len = u32::try_from(line.len()).ok()?;

        (owner == position).then_some((value, len))
    }

    // The largest magnitude in the position, and how many entries finding it read.
    fn column_max(&self, position: slot::Position) -> Option<(f64, u64)> {
        let column = self.column(position)?;
        let max = column.iter().try_fold(0.0, |max: f64, &entry| {
            let mag = self.at(position, entry)?.abs();
            Some(if mag.is_nan() || mag > max { mag } else { max })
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
            .and_then(|line| line.iter().position(|&(_, entry, _)| entry == position))
            .ok_or(missing)?;
        let (value, in_column) =
            self.unlink_row_at(row, u32::try_from(slot).map_err(|_| missing)?, position)?;

        Ok((value, in_column, (slot as u64).saturating_add(1)))
    }

    // Removes the entry at `slot` if it still holds `position`, returning `Some(in_column)` when
    // unlinked or `None` when another entry was swapped into `slot`.
    fn try_unlink_row_at(
        &mut self,
        row: slot::Row,
        slot: u32,
        position: slot::Position,
    ) -> Result<Option<u32>, session::InvariantError> {
        let missing = session::InvariantError {
            at: "submatrix::unlink_row",
        };
        let matches = self
            .row(row)
            .and_then(|line| line.get(slot as usize))
            .is_some_and(|&(_, owner, _)| owner == position);
        if !matches {
            return Ok(None);
        }
        let (_, _, in_column) = self.rows.remove_at(row, slot)?;
        self.nonzeros = self.nonzeros.saturating_sub(1);

        if let Some(&(_, moved, twin)) = self.row(row).and_then(|line| line.get(slot as usize)) {
            let (_, back) = self
                .columns
                .line_mut(moved)
                .and_then(|line| line.get_mut(twin as usize))
                .ok_or(missing)?;
            *back = slot;
        }
        Ok(Some(in_column))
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
        let &(_, owner, _) = self
            .row(row)
            .and_then(|line| line.get(slot as usize))
            .ok_or(missing)?;
        if owner != position {
            return Err(missing);
        }
        let (value, _, in_column) = self.rows.remove_at(row, slot)?;
        self.nonzeros = self.nonzeros.saturating_sub(1);

        if let Some(&(_, moved, twin)) = self.row(row).and_then(|line| line.get(slot as usize)) {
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
        self.columns.fill(size, STALE_MAX);
    }

    // Reads the position's entries only when no step has left its maximum known.
    pub(crate) fn know(
        &mut self,
        position: slot::Position,
        matrix: &Submatrix,
    ) -> Result<f64, session::InvariantError> {
        let missing = session::InvariantError { at: "maxima::know" };
        let maximum = self.columns.get_mut(position).ok_or(missing)?;

        let current = *maximum;
        if !is_stale(current) {
            return Ok(current);
        }
        let (value, read) = matrix.column_max(position).ok_or(missing)?;

        *maximum = value;
        self.read = self.read.saturating_add(read);
        Ok(value)
    }

    pub(crate) fn known(&self, position: slot::Position) -> Option<f64> {
        let value = *self.columns.get(position)?;
        (!is_stale(value)).then_some(value)
    }

    // Entries read to find maxima since the last call.
    pub(crate) fn take_read(&mut self) -> u64 {
        std::mem::take(&mut self.read)
    }
}

#[inline]
fn change_max(
    columns: &mut [f64],
    position: slot::Position,
    old: f64,
    new: f64,
) -> Result<(), session::InvariantError> {
    let maximum = columns
        .get_mut(position.slot())
        .ok_or(session::InvariantError {
            at: "maxima::change",
        })?;
    let value = *maximum;
    if is_stale(value) {
        return Ok(());
    }
    if value.is_nan() {
        *maximum = STALE_MAX;
        return Ok(());
    }
    let (old, new) = (old.abs(), new.abs());
    if old < value {
        if new > value || new.is_nan() {
            *maximum = new;
        }
    } else if new >= old {
        *maximum = new;
    } else {
        *maximum = STALE_MAX;
    }
    Ok(())
}

impl Step {
    pub(crate) fn new() -> Step {
        Step {
            pivot_row_pos: Vec::new(),
            pivot_row_val: Vec::new(),
            pivot_row_slot: Vec::new(),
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
}

// Field-level invariant tests for `Submatrix` and `Maxima`.

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::{session, slot};

    impl super::Submatrix {
        // Whether every entry of every line points at its twin, which points back, and the tracked
        // nonzero count matches the sum of row lengths.
        pub(crate) fn linked(&self, size: u32) -> bool {
            let mut counted = 0_u64;
            let links_ok = (0..size).all(|line| {
                let (row, position) = (slot::Row::from_slot(line), slot::Position::from_slot(line));

                self.row(row).is_some_and(|entries| {
                    counted = counted.saturating_add(entries.len() as u64);
                    (0_u32..).zip(entries).all(|(slot, &(_, position, twin))| {
                        self.column(position)
                            .and_then(|pattern| pattern.get(twin as usize))
                            .is_some_and(|&back| back == (row, slot))
                    })
                }) && self.column(position).is_some_and(|pattern| {
                    (0_u32..).zip(pattern).all(|(slot, &(row, twin))| {
                        self.row(row)
                            .and_then(|entries| entries.get(twin as usize))
                            .is_some_and(|&(_, back, at)| (back, at) == (position, slot))
                    })
                })
            });
            links_ok && counted == self.nonzeros
        }
    }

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
            .find(|&&(_, entry, _)| entry == position)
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

    #[test]
    fn column_max_propagates_nan() {
        let mut matrix = super::Submatrix::new();
        matrix.reset(2);
        let pos = slot::Position::from_slot(0);
        matrix
            .insert(slot::Row::from_slot(0), pos, f64::NAN)
            .unwrap();
        matrix.insert(slot::Row::from_slot(1), pos, 5.0).unwrap();

        let (max, read) = matrix.column_max(pos).unwrap();
        assert!(max.is_nan(), "expected NaN max, got {max}");
        assert_eq!(read, 2);
    }

    #[test]
    fn maxima_change_does_not_overwrite_known_nan() {
        let mut matrix = super::Submatrix::new();
        matrix.reset(1);
        let pos = slot::Position::from_slot(0);
        matrix.insert(slot::Row::from_slot(0), pos, 5.0).unwrap();
        matrix.insert(slot::Row::from_slot(0), pos, 1.0).unwrap();

        let mut maxima = super::Maxima::new();
        maxima.reset(1);
        assert_eq!(maxima.know(pos, &matrix).unwrap(), 5.0);

        // old=1.0 < 5.0 and new=NaN sets Known(NaN); subsequent finite update must mark Stale
        // instead of overwriting Known(NaN) with Known(2.0).
        super::change_max(maxima.columns.values_mut(), pos, 1.0, f64::NAN).unwrap();
        assert!(maxima.known(pos).is_some_and(f64::is_nan));
        super::change_max(maxima.columns.values_mut(), pos, 1.0, 2.0).unwrap();
        assert_eq!(maxima.known(pos), None);
    }
}
