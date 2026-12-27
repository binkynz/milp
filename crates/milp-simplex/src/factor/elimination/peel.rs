//! Column singleton peeling directly in U's row storage, before any active submatrix exists.
//!
//! Most of a nearly triangular basis pivots on column singletons, whose rows move to U unchanged.
//! Peeling needs only each position's count of unpivoted entries and the exclusive-or of their
//! rows, which names the last one left. Whatever is not peeled is loaded into the active submatrix
//! in the order that eliminating the same pivots there one by one would have left it.
//!
//! # References
//!
//! - William Orchard-Hays (1968). Advanced Linear-Programming Computing Techniques. McGraw-Hill, New York.
//! - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.

use milp_core::index::{self, Key as _};

use crate::factor::{active, upper};
use crate::{policy, session, slot, sparse};

// A row index no basis has: marks a position that already holds a pivot.
const PIVOTED: u32 = u32::MAX;

// A position's entries in rows not yet pivoted: how many, and the exclusive-or of their rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pending {
    count: u32,
    rows: u32,
}

impl Pending {
    const EMPTY: Pending = Pending { count: 0, rows: 0 };
    const DONE: Pending = Pending {
        count: 0,
        rows: PIVOTED,
    };

    fn is_pivoted(self) -> bool {
        self.rows == PIVOTED
    }
}

// Where a row's entries go while factorising.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placement {
    // Into U behind the row's own logical pivot.
    Logical,
    // Into U's row, from where the row is peeled or handed to the active submatrix.
    Active,
    // Peeled: the row pivoted on a column singleton and its entries stay in U.
    Peeled,
}

// A row and position to pivot on, and the entry's slot in U's row.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Singleton {
    row: slot::Row,
    position: slot::Position,
    slot: u32,
    value: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Peel {
    placement: index::Vec<slot::Row, Placement>,
    pending: index::Vec<slot::Position, Pending>,
    remaining: u32,
    queue: Vec<(slot::Var, slot::Position)>,
    batch: Vec<Singleton>,
    shape: Shape,
    replay: Replay,
}

// How many entries the basis loads into each line of U, how many of each position's are in active
// rows, and the entries themselves in loading order, so that loading does not fetch the scattered
// columns again.
#[derive(Clone, Debug, Default, PartialEq)]
struct Shape {
    rows: index::Vec<slot::Row, u32>,
    columns: index::Vec<slot::Position, u32>,
    active: index::Vec<slot::Position, u32>,
    entries: Vec<Entry>,
}

// One entry of a basic structural column, and where its row sends it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Entry {
    value: f64,
    row: slot::Row,
    placed: Placement,
}

// Scratch for the entry order that swap-removing a position's peeled rows leaves.
#[derive(Clone, Debug, Default, PartialEq)]
struct Replay {
    line: Vec<(slot::Row, f64)>,
    peeled: Vec<(u32, slot::Row)>,
    slots: index::Vec<slot::Row, u32>,
    touched: Vec<(u32, slot::Position)>,
}

// The basis being factorised: its variables by position, and the structural columns.
#[derive(Clone, Copy)]
pub(super) struct Columns<'a> {
    pub(super) basic: &'a index::Vec<slot::Position, slot::Var>,
    pub(super) matrix: &'a sparse::Lines<slot::Row, f64>,
}

impl<'a> Columns<'a> {
    // The entries of the structural at `position`, or `None` where a logical is basic.
    fn structural(
        self,
        var: slot::Var,
    ) -> Result<Option<impl Iterator<Item = (slot::Row, f64)> + 'a>, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"peel::structural",
        };
        let column = u32::try_from(var.slot()).map_err(|_| missing)?;
        if column >= self.matrix.count() {
            return Ok(None);
        }
        let line = self.matrix.line(column).ok_or(missing)?;

        Ok(Some(line.filter(|&(_, value)| value != 0.0)))
    }

    fn logical(self, var: slot::Var) -> Option<slot::Row> {
        u32::try_from(var.slot())
            .ok()?
            .checked_sub(self.matrix.count())
            .filter(|&row| row < self.basic.count())
            .map(slot::Row::from_slot)
    }
}

impl Peel {
    pub(super) fn new() -> Peel {
        Peel {
            placement: index::Vec::new(),
            pending: index::Vec::new(),
            remaining: 0,
            queue: Vec::new(),
            batch: Vec::new(),
            shape: Shape::default(),
            replay: Replay::default(),
        }
    }

    // Rows still without a pivot.
    pub(super) fn remaining(&self) -> u32 {
        self.remaining
    }

    // Loads the basis into an emptied U: each logical pivots on its own row, and every structural
    // entry goes to its row, those behind a logical's pivot to their column too.
    pub(super) fn load(
        &mut self,
        columns: Columns<'_>,
        upper: &mut upper::Upper,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: &"peel::load" };
        let size = columns.basic.count();

        self.placement.fill(size, Placement::Active);
        self.remaining = size;
        for (position, &var) in columns.basic.iter() {
            if let Some(row) = columns.logical(var) {
                let placed = self.placement.get_mut(row).ok_or(missing)?;
                if *placed == Placement::Logical {
                    return Err(session::InvariantError {
                        at: &"peel::load duplicate logical",
                    });
                }
                *placed = Placement::Logical;
                self.remaining = self.remaining.checked_sub(1).ok_or(missing)?;
                upper.pivot(row, position, -1.0)?;
            }
        }

        self.measure(columns)?;
        upper.lay_out(&self.shape.rows, &self.shape.columns)?;
        let mut entries = self.shape.entries.iter();
        for (position, &count) in self.shape.columns.iter() {
            for &Entry { value, row, placed } in entries.by_ref().take(count as usize) {
                match placed {
                    Placement::Logical => upper.push(row, position, value)?,
                    Placement::Active | Placement::Peeled => upper.stage(row, position, value)?,
                }
            }
        }
        upper.finish_staging()
    }

    // Counts the entries of each line. A structural's U column is given room for all its entries:
    // those its active part does not leave in L end up there too.
    fn measure(&mut self, columns: Columns<'_>) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"peel::measure",
        };
        let size = columns.basic.count();
        self.shape.rows.fill(size, 0);
        self.shape.columns.clear();
        self.shape.active.clear();
        self.shape.entries.clear();
        self.pending.clear();
        for (_, &var) in columns.basic.iter() {
            let Some(entries) = columns.structural(var)? else {
                self.shape.columns.push(0);
                self.shape.active.push(0);
                self.pending.push(Pending::DONE);
                continue;
            };
            let mut total = 0_u32;
            let mut pending = Pending::EMPTY;
            for (row, value) in entries {
                *self.shape.rows.get_mut(row).ok_or(missing)? += 1;
                total += 1;
                let placed = *self.placement.get(row).ok_or(missing)?;
                self.shape.entries.push(Entry { value, row, placed });
                if placed == Placement::Active {
                    pending.count += 1;
                    pending.rows ^= u32::try_from(row.slot()).map_err(|_| missing)?;
                }
            }
            self.shape.columns.push(total);
            self.shape.active.push(pending.count);
            self.pending.push(pending);
        }
        Ok(())
    }

    // Pivots on column singletons until none acceptable is left. A wave takes at most one
    // singleton per row and then peels them all, which makes the next wave's singletons.
    pub(super) fn run(
        &mut self,
        basic: &index::Vec<slot::Position, slot::Var>,
        upper: &mut upper::Upper,
        cancel: &mut super::Cancel<'_>,
    ) -> Result<super::Completion, session::InvariantError> {
        let missing = session::InvariantError { at: &"peel::run" };
        self.queue.clear();
        for ((position, pending), &var) in self.pending.iter().zip(basic.values()) {
            if pending.count == 1 {
                self.queue.push((var, position));
            }
        }
        // Columns in the model order, because the queue pops its first entries before the later
        // ones add to it.
        self.queue.sort_unstable_by_key(|&(var, _)| var);

        let mut head = 0;
        let mut steps = 0_u32;
        while head < self.queue.len() {
            self.batch.clear();
            for &(_, position) in self.queue.get(head..).ok_or(missing)? {
                if (steps & 63) == 0 && cancel.poll() {
                    return Ok(super::Completion::Cancelled);
                }
                steps = steps.wrapping_add(1);

                let pending = *self.pending.get(position).ok_or(missing)?;
                if pending.count != 1 {
                    continue;
                }
                let row = slot::Row::from_slot(pending.rows);
                let placed = self.placement.get_mut(row).ok_or(missing)?;
                if *placed != Placement::Active {
                    continue;
                }
                let (slot, value) = upper.staged(row, position).ok_or(missing)?;
                if !value.is_finite() || value.abs() < policy::LU_PIVOT_ABSOLUTE {
                    continue;
                }
                *placed = Placement::Peeled;
                self.batch.push(Singleton {
                    row,
                    position,
                    slot,
                    value,
                });
            }
            head = self.queue.len();

            for singleton in &self.batch {
                if (steps & 63) == 0 && cancel.poll() {
                    return Ok(super::Completion::Cancelled);
                }
                steps = steps.wrapping_add(1);

                let &Singleton {
                    row,
                    position,
                    slot,
                    value,
                } = singleton;
                let row_slot = u32::try_from(row.slot()).map_err(|_| missing)?;
                let (pending, queue) = (&mut self.pending, &mut self.queue);
                upper.pivot(row, position, value)?;
                *pending.get_mut(position).ok_or(missing)? = Pending::DONE;
                upper.settle(row, slot, |after| {
                    let left = pending.get_mut(after).ok_or(missing)?;
                    left.count = left.count.checked_sub(1).ok_or(missing)?;
                    left.rows ^= row_slot;
                    if left.count == 1 {
                        queue.push((*basic.get(after).ok_or(missing)?, after));
                    }
                    Ok(())
                })?;
                self.remaining = self.remaining.checked_sub(1).ok_or(missing)?;
            }
        }
        Ok(super::Completion::Complete)
    }

    // Moves every row not peeled from U to an emptied active submatrix, from the entries `load`
    // left in loading order.
    pub(super) fn hand_over(
        &mut self,
        upper: &mut upper::Upper,
        active: &mut active::Active,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"peel::hand_over",
        };
        let size = self.placement.count();
        for ((row, &placed), length) in self.placement.iter().zip(self.shape.rows.values_mut()) {
            if placed == Placement::Active {
                upper.unstage(row)?;
            } else {
                *length = 0;
            }
        }
        for (pending, length) in self
            .pending
            .values()
            .iter()
            .zip(self.shape.active.values_mut())
        {
            if pending.is_pivoted() {
                *length = 0;
            }
        }
        active.reset(size);
        active.lay_out(&self.shape.rows, &self.shape.active)?;

        self.replay.touched.clear();
        self.replay.slots.fill(size, 0);
        let mut unpivoted = self
            .placement
            .iter()
            .filter(|&(_, &placed)| placed == Placement::Active);
        let mut entries = self.shape.entries.as_slice();
        for ((position, &pending), &count) in self.pending.iter().zip(self.shape.columns.values()) {
            let (column, rest) = entries.split_at_checked(count as usize).ok_or(missing)?;
            entries = rest;
            if pending.is_pivoted() {
                continue;
            }
            if self.shape.active.get(position) == Some(&pending.count) {
                for &Entry { value, row, .. } in column {
                    if self.placement.get(row) == Some(&Placement::Active) {
                        active.insert(row, position, value)?;
                    }
                }
            } else {
                let last = self.replay.run(column, &self.placement, upper)?;
                self.replay.touched.push((last, position));
                for &(row, value) in &self.replay.line {
                    active.insert(row, position, value)?;
                }
            }
            let (row, _) = unpivoted.next().ok_or(missing)?;
            active.activate(row, position)?;
        }
        if unpivoted.next().is_some() {
            return Err(missing);
        }

        // The search visits lines of equal count latest change first: positions in the order their
        // last entries were peeled, then those never touched.
        active.sort()?;
        self.replay.touched.sort_unstable();
        for &(_, position) in &self.replay.touched {
            active.requeue_column(position)?;
        }
        Ok(())
    }
}

impl Replay {
    // Leaves in `line` the column's active entries as swap-removing its peeled rows in pivot order
    // leaves them; returns the last peeled row's rank.
    fn run(
        &mut self,
        entries: &[Entry],
        placement: &index::Vec<slot::Row, Placement>,
        upper: &upper::Upper,
    ) -> Result<u32, session::InvariantError> {
        let missing = session::InvariantError { at: &"replay::run" };
        self.line.clear();
        self.peeled.clear();
        for &Entry { value, row, .. } in entries {
            match placement.get(row).ok_or(missing)? {
                Placement::Logical => continue,
                Placement::Active => {}
                Placement::Peeled => {
                    self.peeled.push((upper.rank(row).ok_or(missing)?, row));
                }
            }
            *self.slots.get_mut(row).ok_or(missing)? =
                u32::try_from(self.line.len()).map_err(|_| missing)?;
            self.line.push((row, value));
        }
        self.peeled.sort_unstable();

        for &(_, row) in &self.peeled {
            let slot = *self.slots.get(row).ok_or(missing)?;
            let at = slot as usize;
            if self.line.get(at).is_none_or(|&(owner, _)| owner != row) {
                return Err(missing);
            }
            self.line.swap_remove(at);
            if let Some(&(moved, _)) = self.line.get(at) {
                *self.slots.get_mut(moved).ok_or(missing)? = slot;
            }
        }
        self.peeled.last().map(|&(rank, _)| rank).ok_or(missing)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_core::index::{self, Key as _};

    use crate::factor::elimination::{self, peel};
    use crate::factor::{active, eta, submatrix, upper};
    use crate::{policy, slot, sparse};

    type Basic = index::Vec<slot::Position, slot::Var>;
    type Matrix = sparse::Lines<slot::Row, f64>;

    // The same peeling on a fully loaded active submatrix, eliminating one pivot at a time.
    fn reference(basic: &Basic, matrix: &Matrix) -> (upper::Upper, active::Active) {
        let (size, structurals) = (basic.count(), matrix.count());
        let logical = |var: slot::Var| u32::try_from(var.slot()).unwrap().checked_sub(structurals);
        let mut upper = upper::Upper::new();
        let mut active = active::Active::new();
        let mut workspace = submatrix::Workspace::new();
        upper.reset(size);
        active.reset(size);
        workspace.reset(size);

        let mut own = vec![false; size as usize];
        for (position, &var) in basic.iter() {
            if let Some(row) = logical(var) {
                *own.get_mut(row as usize).unwrap() = true;
                upper
                    .pivot(slot::Row::from_slot(row), position, -1.0)
                    .unwrap();
            }
        }
        let mut free = (0..size).filter(|&row| !own.get(row as usize).unwrap());
        for (position, &var) in basic.iter() {
            if logical(var).is_some() {
                continue;
            }
            for (row, value) in matrix.line(u32::try_from(var.slot()).unwrap()).unwrap() {
                if value == 0.0 {
                    continue;
                }
                if *own.get(row.slot()).unwrap() {
                    upper.push(row, position, value).unwrap();
                } else {
                    active.insert(row, position, value).unwrap();
                }
            }
            let row = slot::Row::from_slot(free.next().unwrap());
            active.activate(row, position).unwrap();
        }
        active.sort().unwrap();

        let mut queue: Vec<(slot::Var, slot::Position)> = active
            .live_columns()
            .filter(|&position| active.column_length(position) == Some(1))
            .map(|position| (*basic.get(position).unwrap(), position))
            .collect();
        queue.sort_unstable_by_key(|&(var, _)| var);
        while !queue.is_empty() {
            let mut batch: Vec<(slot::Row, slot::Position)> = Vec::new();
            for (_, position) in queue.drain(..) {
                let Some(&[entry]) = active.column(position) else {
                    continue;
                };
                let (value, _) = active.at_with_row_length(position, entry).unwrap();
                if batch.iter().all(|&(row, _)| row != entry.0)
                    && value.is_finite()
                    && value.abs() >= policy::LU_PIVOT_ABSOLUTE
                {
                    batch.push((entry.0, position));
                }
            }
            for (row, position) in batch {
                let after: Vec<slot::Position> = active
                    .row(row)
                    .unwrap()
                    .iter()
                    .map(|&(_, entry, _)| entry)
                    .filter(|&entry| entry != position)
                    .collect();
                let mut lower = eta::Etas::new();
                active
                    .eliminate(row, position, &mut upper, &mut lower, &mut workspace)
                    .unwrap();
                assert_eq!(lower.nonzeros(), 0);
                for position in after {
                    if active.column_length(position) == Some(1) {
                        queue.push((*basic.get(position).unwrap(), position));
                    }
                }
            }
        }
        (upper, active)
    }

    fn peeled(
        basic: &Basic,
        matrix: &Matrix,
        peel: &mut peel::Peel,
        upper: &mut upper::Upper,
        active: &mut active::Active,
    ) -> u32 {
        let columns = peel::Columns { basic, matrix };
        let mut cancel = elimination::Cancel { flag: None };
        upper.reset(basic.count());
        peel.load(columns, upper).unwrap();
        assert_eq!(
            peel.run(basic, upper, &mut cancel).unwrap(),
            elimination::Completion::Complete
        );
        peel.hand_over(upper, active).unwrap();
        peel.remaining()
    }

    fn bucketed<I: index::Key>(buckets: &active::Buckets<I>, size: u32) -> Vec<Vec<usize>> {
        (0..=size)
            .map(|count| {
                std::iter::successors(buckets.first(count), |&member| buckets.next(member))
                    .map(index::Key::slot)
                    .collect()
            })
            .collect()
    }

    fn assert_same(size: u32, ours: &active::Active, theirs: &active::Active) {
        assert_eq!(ours.remaining(), theirs.remaining());
        assert_eq!(ours.nonzeros(), theirs.nonzeros());
        assert!(ours.live_rows().eq(theirs.live_rows()));
        assert!(ours.live_columns().eq(theirs.live_columns()));
        let bits = |active: &active::Active, row| -> Vec<(u64, slot::Position, u32)> {
            let line = active.row(slot::Row::from_slot(row)).unwrap();
            line.iter()
                .map(|&(v, p, twin)| (v.to_bits(), p, twin))
                .collect()
        };
        for line in 0..size {
            let position = slot::Position::from_slot(line);
            assert_eq!(bits(ours, line), bits(theirs, line));
            assert_eq!(ours.column(position), theirs.column(position));
        }
        assert_eq!(
            bucketed(ours.row_buckets(), size),
            bucketed(theirs.row_buckets(), size)
        );
        assert_eq!(
            bucketed(ours.column_buckets(), size),
            bucketed(theirs.column_buckets(), size)
        );
    }

    fn assert_matches_reference(
        basic: &Basic,
        matrix: &Matrix,
        peel: &mut peel::Peel,
        upper: &mut upper::Upper,
        active: &mut active::Active,
    ) {
        let remaining = peeled(basic, matrix, peel, upper, active);
        let (expected_upper, expected_active) = reference(basic, matrix);
        assert_eq!(remaining, expected_active.remaining());
        assert_eq!(upper.nonzeros(), expected_upper.nonzeros());
        assert_eq!(upper.lines(), expected_upper.lines());
        assert_same(basic.count(), active, &expected_active);
    }

    // `size` columns over `size` rows, mostly triangular so that peeling runs in long chains.
    fn matrix() -> impl Strategy<Value = (Vec<Vec<(u32, f64)>>, Vec<u32>)> {
        let value = prop_oneof![
            12 => (-8_i32..9).prop_map(f64::from),
            1 => Just(1e-14),
            1 => Just(f64::NAN),
            1 => Just(f64::INFINITY),
        ];
        (1_u32..28).prop_flat_map(move |size| {
            let entry = (0..size, 0_u32..10, value.clone());
            let columns = prop::collection::vec(prop::collection::vec(entry, 0..5), size as usize)
                .prop_map(move |columns| {
                    (0_u32..)
                        .zip(columns)
                        .map(|(column, entries)| {
                            let mut rows = std::collections::BTreeMap::from([(column, 2.0)]);
                            for (row, loose, value) in entries {
                                rows.insert(
                                    if loose == 0 { row } else { row % (column + 1) },
                                    value,
                                );
                            }
                            rows.into_iter().collect()
                        })
                        .collect::<Vec<Vec<(u32, f64)>>>()
                });
            let keys = prop::collection::vec(any::<u32>(), size as usize);
            (columns, keys)
        })
    }

    fn lines(columns: &[Vec<(u32, f64)>]) -> Matrix {
        sparse::Lines::from_lines(columns.iter().map(|column| {
            column
                .iter()
                .map(|&(row, value)| (slot::Row::from_slot(row), value))
        }))
    }

    proptest! {
        #[test]
        fn peeling_in_u_leaves_what_eliminating_one_by_one_leaves(
            (columns, keys) in matrix(),
            (other, _) in matrix(),
        ) {
            let (mut peel, mut upper, mut active) =
                (peel::Peel::new(), upper::Upper::new(), active::Active::new());
            // Buffers left by an unrelated basis must not show in the next one.
            let stale: Basic = (0..u32::try_from(other.len()).unwrap())
                .map(slot::Var::from_slot)
                .collect();
            peeled(&stale, &lines(&other), &mut peel, &mut upper, &mut active);

            // Positions in a random order, about one in four rows basic on its own logical.
            let size = u32::try_from(columns.len()).unwrap();
            let mut order: Vec<(u32, u32)> = keys.iter().copied().zip(0..size).collect();
            order.sort_unstable();
            let basic: Basic = order
                .iter()
                .map(|&(key, column)| {
                    slot::Var::from_slot(if key % 4 == 0 { size + column } else { column })
                })
                .collect();
            assert_matches_reference(&basic, &lines(&columns), &mut peel, &mut upper, &mut active);
        }
    }

    #[test]
    fn a_non_finite_singleton_is_left_to_the_active_submatrix() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e-14] {
            let matrix = lines(&[vec![(0, bad)], vec![(0, 1.0), (1, 3.0)]]);
            let basic: Basic = (0..2).map(slot::Var::from_slot).collect();
            let (mut peel, mut upper, mut active) = (
                peel::Peel::new(),
                upper::Upper::new(),
                active::Active::new(),
            );
            assert_matches_reference(&basic, &matrix, &mut peel, &mut upper, &mut active);
            assert_eq!(peel.remaining(), 2);
        }
    }

    #[test]
    fn a_duplicate_logical_is_an_invariant_error() {
        let matrix = lines(&[vec![(0, 1.0)]]);
        let basic: Basic = [1, 1].into_iter().map(slot::Var::from_slot).collect();
        let mut upper = upper::Upper::new();
        upper.reset(2);
        let columns = peel::Columns {
            basic: &basic,
            matrix: &matrix,
        };
        assert!(peel::Peel::new().load(columns, &mut upper).is_err());
    }
}
