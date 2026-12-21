//! Active submatrix with twin-slot row/column storage and Gaussian elimination step.
//!
//! Twin-slot links so both row and column unlinking and value reads proceed directly by slot without linear line searches; column maxima kept known across steps.
//!
//! # References
//!
//! - I. S. Duff, A. M. Erisman, J. K. Reid (1986). Direct Methods for Sparse Matrices. Oxford University Press (Clarendon Press), Oxford.
//! - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.

use milp_core::index::{self, Key as _};

use crate::factor::{arena, eta, upper};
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

        if let Some(&(moved, _, twin)) = self.row(row).and_then(|line| line.get(slot as usize)) {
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
        if value.is_nan() {
            *maximum = Maximum::Stale;
            return Ok(());
        }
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
        maxima.change(pos, 1.0, f64::NAN).unwrap();
        assert!(maxima.known(pos).is_some_and(f64::is_nan));
        maxima.change(pos, 1.0, 2.0).unwrap();
        assert_eq!(maxima.known(pos), None);
    }
}
