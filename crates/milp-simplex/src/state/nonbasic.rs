//! Row-wise PRICE over the nonbasic part of long rows.
//!
//! Only rows of at least PRICE_DENSE_ROW entries keep a nonbasic copy, kept in step with every basis change, refill, repair, append and hot-start copy; debug cross-check against the partition.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - Robert E. Bixby (2002). Solving real-world linear programs: a decade and more of progress. Operations Research 50(1):3-15.

use crate::index::Key as _;
use crate::state::partition;
use crate::{index, invariant, sparse, tolerance};

// The long rows of the scaled matrix over the nonbasic structurals alone, which PRICE reads
// instead of every entry of such a row and discarding the basic ones. Only rows of at least
// `PRICE_DENSE_ROW` entries are kept: a short row costs PRICE little, and keeping it would cost
// every pivot its entering and leaving columns' entries in it. A kept row holds its nonbasic
// entries at the front of a block of its full length; an entry leaves by moving the block's last
// into its slot, so a variable changing sides costs its entries in kept rows. The order within a
// row changes as entries come and go: PRICE adds each variable's terms in the order of the rows
// of ρ_r, and the pattern of α_r is tidied after, so that order changes no bit.
#[derive(Debug)]
pub(crate) struct Nonbasic {
    // True when no row reaches `PRICE_DENSE_ROW`, skipping all per-entry/column buffers.
    empty: bool,
    // Whether each row is kept, where its block starts and how many entries it holds.
    kept: Vec<bool>,
    start: Vec<u32>,
    held: Vec<u32>,
    // The block contents: variable, value, and the matrix entry the slot holds.
    var: Vec<index::Var>,
    value: Vec<f64>,
    holds: Vec<u32>,
    // Per matrix entry, in row-wise order: its row and value, its slot while it is held, and the
    // matrix entries of its column, as one list per column.
    row: Vec<index::Row>,
    entry_value: Vec<f64>,
    slot: Vec<u32>,
    column_start: Vec<u32>,
    column: Vec<u32>,
    // Entries placed or moved since the last call to `take_upkeep`.
    upkeep: u64,
}

impl Nonbasic {
    const ABSENT: u32 = u32::MAX;

    // Every structural nonbasic, as on the slack basis. The matrix's own offsets are in range by
    // construction, so a miss here can only skip an entry, which `agrees` would report.
    pub(crate) fn new(by_row: &sparse::Lines<index::Var, f64>, structurals: u32) -> Nonbasic {
        let rows = by_row.count();
        let kept: Vec<bool> = (0..rows)
            .map(|row| by_row.length(row).unwrap_or(0) >= tolerance::PRICE_DENSE_ROW)
            .collect();
        if !kept.iter().any(|&row_kept| row_kept) {
            return Nonbasic {
                empty: true,
                kept,
                start: Vec::new(),
                held: Vec::new(),
                var: Vec::new(),
                value: Vec::new(),
                holds: Vec::new(),
                row: Vec::new(),
                entry_value: Vec::new(),
                slot: Vec::new(),
                column_start: Vec::new(),
                column: Vec::new(),
                upkeep: 0,
            };
        }
        let start: Vec<u32> = std::iter::once(0)
            .chain((0..rows).zip(&kept).scan(0_u32, |total, (row, &kept)| {
                let length = u32::try_from(by_row.length(row).unwrap_or(0)).unwrap_or(u32::MAX);
                *total = total.saturating_add(if kept { length } else { 0 });
                Some(*total)
            }))
            .collect();
        let (row, (entry_var, entry_value)): (Vec<index::Row>, (Vec<index::Var>, Vec<f64>)) = (0
            ..rows)
            .zip(&kept)
            .filter(|&(_, &kept)| kept)
            .flat_map(|(row, _)| {
                by_row
                    .line(row)
                    .into_iter()
                    .flatten()
                    .map(move |(var, value)| (index::Row::from_slot(row), (var, value)))
            })
            .unzip();
        let entries = u32::try_from(row.len()).unwrap_or(u32::MAX);

        let mut column_start = vec![0_u32; structurals as usize + 1];
        for var in &entry_var {
            if let Some(count) = column_start.get_mut(var.slot() + 1) {
                *count += 1;
            }
        }
        let mut total = 0;
        for slot in &mut column_start {
            total += *slot;
            *slot = total;
        }
        let mut cursor = column_start.clone();
        let mut column = vec![0_u32; entry_var.len()];
        for (entry, var) in (0_u32..).zip(&entry_var) {
            let Some(next) = cursor.get_mut(var.slot()) else {
                continue;
            };
            if let Some(stored) = column.get_mut(*next as usize) {
                *stored = entry;
                *next += 1;
            }
        }

        Nonbasic {
            empty: false,
            kept,
            held: start
                .windows(2)
                .map(|pair| match pair {
                    [begin, end] => end.saturating_sub(*begin),
                    _ => 0,
                })
                .collect(),
            start,
            var: entry_var,
            value: entry_value.clone(),
            holds: (0..entries).collect(),
            row,
            entry_value,
            slot: (0..entries).collect(),
            column_start,
            column,
            upkeep: 0,
        }
    }

    pub(crate) fn keeps(&self, row: index::Row) -> bool {
        !self.empty && self.kept.get(row.slot()).copied().unwrap_or(false)
    }

    pub(crate) fn row_len(&self, row: index::Row) -> Option<usize> {
        if self.empty {
            return Some(0);
        }
        self.held.get(row.slot()).map(|&held| held as usize)
    }

    // The nonbasic entries of a kept row as contiguous slices, in no particular order.
    pub(crate) fn row_slices(&self, row: index::Row) -> Option<(&[index::Var], &[f64])> {
        if self.empty {
            return None;
        }
        let begin = *self.start.get(row.slot())? as usize;
        let end = begin + *self.held.get(row.slot())? as usize;
        let vars = self.var.get(begin..end)?;
        let values = self.value.get(begin..end)?;

        Some((vars, values))
    }

    // Holds exactly the nonbasic structurals of the partition again.
    pub(crate) fn refill(
        &mut self,
        partition: &partition::Partition,
    ) -> Result<(), invariant::Error> {
        if self.empty {
            return Ok(());
        }
        self.held.fill(0);
        self.slot.fill(Nonbasic::ABSENT);
        for slot in 0..self.structurals() {
            let var = index::Var::from_slot(slot);
            if !partition.is_basic(var)? {
                self.insert(var)?;
            }
        }
        Ok(())
    }

    // The entering variable becomes basic and the leaving one nonbasic; logicals hold no entries.
    pub(crate) fn exchange(
        &mut self,
        entering: index::Var,
        leaving: index::Var,
    ) -> Result<(), invariant::Error> {
        if self.empty {
            return Ok(());
        }
        if entering.slot() < self.structurals() as usize {
            self.remove(entering)?;
        }
        if leaving.slot() < self.structurals() as usize {
            self.insert(leaving)?;
        }
        Ok(())
    }

    // Just built and refilled afresh over a model with rows appended at once: the upkeep becomes
    // that of a refill over its leading `rows` rows only, the model the first of them made.
    pub(crate) fn refilled_to(&mut self, rows: usize) {
        if self.empty {
            self.upkeep = 0;
            return;
        }
        self.upkeep = self.held_through(rows);
    }

    // Adds the upkeep that refills over the models of each of `models` leading rows would count,
    // from the entries the rows hold now.
    pub(crate) fn refilled_over(&mut self, models: std::ops::Range<usize>) {
        if self.empty {
            return;
        }
        let mut model = self.held_through(models.start);
        let mut over: u64 = 0;
        for row in models {
            over = over.saturating_add(model);
            model = model.saturating_add(self.held.get(row).map_or(0, |&held| u64::from(held)));
        }
        self.upkeep = self.upkeep.saturating_add(over);
    }

    // The entries the leading `rows` rows hold.
    fn held_through(&self, rows: usize) -> u64 {
        self.held
            .iter()
            .take(rows)
            .map(|&held| u64::from(held))
            .sum()
    }

    pub(crate) fn take_upkeep(&mut self) -> u64 {
        std::mem::take(&mut self.upkeep)
    }

    // Whether a kept row holds exactly the entries of the matrix's row whose variable is
    // nonbasic, and another row none.
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn agrees(
        &self,
        row: index::Row,
        by_row: &sparse::Lines<index::Var, f64>,
        partition: &partition::Partition,
    ) -> Result<bool, invariant::Error> {
        let missing = invariant::Error {
            at: "nonbasic::agrees",
        };
        let line = u32::try_from(row.slot()).map_err(|_| missing)?;
        let line_entries = by_row.line(line).ok_or(missing)?;
        if !self.keeps(row) {
            return Ok(self.empty || self.held.get(row.slot()).copied() == Some(0));
        }
        let begin = *self.start.get(row.slot()).ok_or(missing)?;
        let next_row = row.slot().checked_add(1).ok_or(missing)?;
        let end = *self.start.get(next_row).ok_or(missing)?;
        let held = *self.held.get(row.slot()).ok_or(missing)?;
        let held_end = begin.checked_add(held).ok_or(missing)?;
        if held_end > end {
            return Ok(false);
        }
        let mut count = 0_u32;
        let mut expected_held = 0_u32;

        for (var, value) in line_entries {
            let Some(entry) = begin.checked_add(count).filter(|&entry| entry < end) else {
                return Ok(false);
            };
            count += 1;
            let slot = *self.slot.get(entry as usize).ok_or(missing)?;

            if partition.is_basic(var)? {
                if slot != Nonbasic::ABSENT {
                    return Ok(false);
                }
                continue;
            }
            if slot < begin || slot >= held_end {
                return Ok(false);
            }
            let slot = slot as usize;
            if self.holds.get(slot) != Some(&entry)
                || self.var.get(slot) != Some(&var)
                || self.value.get(slot).map(|entry| entry.to_bits()) != Some(value.to_bits())
            {
                return Ok(false);
            }
            expected_held += 1;
        }

        Ok(count == end.saturating_sub(begin) && expected_held == held)
    }

    fn structurals(&self) -> u32 {
        u32::try_from(self.column_start.len().saturating_sub(1)).unwrap_or(u32::MAX)
    }

    fn insert(&mut self, var: index::Var) -> Result<(), invariant::Error> {
        let missing = invariant::Error {
            at: "nonbasic::insert",
        };
        let (begin, end) = Nonbasic::span(&self.column_start, var).ok_or(missing)?;

        for at in begin..end {
            let entry = *self.column.get(at).ok_or(missing)?;
            let row = *self.row.get(entry as usize).ok_or(missing)?;
            let held = self.held.get_mut(row.slot()).ok_or(missing)?;
            let slot = self.start.get(row.slot()).ok_or(missing)? + *held;
            *held += 1;

            let placed = self.slot.get_mut(entry as usize).ok_or(missing)?;
            if *placed != Nonbasic::ABSENT {
                return Err(missing);
            }
            *placed = slot;
            *self.var.get_mut(slot as usize).ok_or(missing)? = var;
            *self.value.get_mut(slot as usize).ok_or(missing)? =
                *self.entry_value.get(entry as usize).ok_or(missing)?;
            *self.holds.get_mut(slot as usize).ok_or(missing)? = entry;
        }
        self.upkeep = self.upkeep.saturating_add((end - begin) as u64);
        Ok(())
    }

    fn remove(&mut self, var: index::Var) -> Result<(), invariant::Error> {
        let missing = invariant::Error {
            at: "nonbasic::remove",
        };
        let (begin, end) = Nonbasic::span(&self.column_start, var).ok_or(missing)?;

        for at in begin..end {
            let entry = *self.column.get(at).ok_or(missing)?;
            let row = *self.row.get(entry as usize).ok_or(missing)?;
            let slot = std::mem::replace(
                self.slot.get_mut(entry as usize).ok_or(missing)?,
                Nonbasic::ABSENT,
            );
            let held = self.held.get_mut(row.slot()).ok_or(missing)?;
            *held = held.checked_sub(1).ok_or(missing)?;
            let last = self.start.get(row.slot()).ok_or(missing)? + *held;
            if slot == Nonbasic::ABSENT || slot > last {
                return Err(missing);
            }

            let moved = *self.holds.get(last as usize).ok_or(missing)?;
            let moved_var = *self.var.get(last as usize).ok_or(missing)?;
            let moved_value = *self.value.get(last as usize).ok_or(missing)?;
            *self.holds.get_mut(slot as usize).ok_or(missing)? = moved;
            *self.var.get_mut(slot as usize).ok_or(missing)? = moved_var;
            *self.value.get_mut(slot as usize).ok_or(missing)? = moved_value;
            if moved != entry {
                *self.slot.get_mut(moved as usize).ok_or(missing)? = slot;
            }
        }
        self.upkeep = self.upkeep.saturating_add((end - begin) as u64);
        Ok(())
    }

    // What the slot of a held matrix entry holds: its variable, its value's bits and whether it
    // points back at the entry; None while the entry is absent.
    fn content(&self, entry: usize) -> Option<(Option<index::Var>, Option<u64>, bool)> {
        let slot = *self.slot.get(entry)?;
        if slot == Nonbasic::ABSENT {
            return None;
        }
        let slot = slot as usize;

        Some((
            self.var.get(slot).copied(),
            self.value.get(slot).map(|value| value.to_bits()),
            self.holds.get(slot).map(|&held| held as usize) == Some(entry),
        ))
    }

    fn span(column_start: &[u32], var: index::Var) -> Option<(usize, usize)> {
        let begin = *column_start.get(var.slot())? as usize;
        let end = *column_start.get(var.slot() + 1)? as usize;

        Some((begin, end))
    }
}

// The same rows hold the same entries with the same contents, whatever order the history left
// them in: per matrix entry, the variable and value its slot holds and whether that slot points
// back at it, or nothing while it is absent.
impl PartialEq for Nonbasic {
    fn eq(&self, other: &Nonbasic) -> bool {
        self.empty == other.empty
            && self.kept == other.kept
            && self.start == other.start
            && self.held == other.held
            && self.row == other.row
            && self
                .entry_value
                .iter()
                .map(|value| value.to_bits())
                .eq(other.entry_value.iter().map(|value| value.to_bits()))
            && self.column_start == other.column_start
            && self.column == other.column
            && self.slot.len() == other.slot.len()
            && (0..self.slot.len()).all(|entry| self.content(entry) == other.content(entry))
    }
}

// Field by field, so that copying into an existing value reuses its buffers. The upkeep is the
// engine's own work, drained after every operation, and is not copied.
impl Clone for Nonbasic {
    fn clone(&self) -> Nonbasic {
        Nonbasic {
            empty: self.empty,
            kept: self.kept.clone(),
            start: self.start.clone(),
            held: self.held.clone(),
            var: self.var.clone(),
            value: self.value.clone(),
            holds: self.holds.clone(),
            row: self.row.clone(),
            entry_value: self.entry_value.clone(),
            slot: self.slot.clone(),
            column_start: self.column_start.clone(),
            column: self.column.clone(),
            upkeep: 0,
        }
    }

    fn clone_from(&mut self, source: &Nonbasic) {
        self.empty = source.empty;
        self.kept.clone_from(&source.kept);
        self.start.clone_from(&source.start);
        self.held.clone_from(&source.held);
        self.var.clone_from(&source.var);
        self.value.clone_from(&source.value);
        self.holds.clone_from(&source.holds);
        self.row.clone_from(&source.row);
        self.entry_value.clone_from(&source.entry_value);
        self.slot.clone_from(&source.slot);
        self.column_start.clone_from(&source.column_start);
        self.column.clone_from(&source.column);
    }
}

#[cfg(test)]
mod tests {
    use crate::index::{self, Key as _};
    use crate::sparse;
    use crate::state::nonbasic::Nonbasic;
    use crate::state::partition;

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, bound: u32) -> u32 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            u32::try_from((z ^ (z >> 31)) % u64::from(bound)).unwrap()
        }
    }

    // Rows of up to `width` entries over `structurals` columns, zeros among them, as PRICE reads
    // every stored entry.
    fn matrix(
        rng: &mut Rng,
        rows: u32,
        structurals: u32,
        width: u32,
    ) -> sparse::Lines<index::Var, f64> {
        sparse::Lines::from_lines((0..rows).map(|_| {
            let mut columns: Vec<u32> = (0..rng.below(width + 1))
                .map(|_| rng.below(structurals))
                .collect();
            columns.sort_unstable();
            columns.dedup();
            columns
                .into_iter()
                .map(|column| (index::Var::from_slot(column), f64::from(rng.below(7)) - 3.0))
                .collect::<Vec<_>>()
        }))
    }

    fn agrees_everywhere(
        nonbasic: &Nonbasic,
        by_row: &sparse::Lines<index::Var, f64>,
        partition: &partition::Partition,
    ) -> bool {
        (0..by_row.count()).all(|row| {
            nonbasic
                .agrees(index::Row::from_slot(row), by_row, partition)
                .unwrap()
        })
    }

    // Random pivots between structurals and logicals keep every long row holding exactly its
    // nonbasic entries and every short row none, and a refill from the partition holds the same
    // entries as the history did.
    #[test]
    fn exchanges_keep_the_rows_of_the_nonbasic_structurals() {
        let mut rng = Rng(3);
        for (rows, structurals, width) in [(5, 50, 80), (40, 90, 60), (60, 70, 70)] {
            let by_row = matrix(&mut rng, rows, structurals, width);
            let mut partition = partition::Partition::slack(structurals, rows);
            let mut nonbasic = Nonbasic::new(&by_row, structurals);
            assert!(agrees_everywhere(&nonbasic, &by_row, &partition));

            for _ in 0..400 {
                let position = index::Position::from_slot(rng.below(rows));
                let entering = index::Var::from_slot(rng.below(structurals + rows));
                if partition.is_basic(entering).unwrap() {
                    continue;
                }
                let leaving = partition
                    .exchange(position, entering, partition::Status::Lower)
                    .unwrap();
                nonbasic.exchange(entering, leaving).unwrap();
                assert!(agrees_everywhere(&nonbasic, &by_row, &partition));
            }

            let mut refilled = Nonbasic::new(&by_row, structurals);
            refilled.refill(&partition).unwrap();
            assert!(agrees_everywhere(&refilled, &by_row, &partition));
            assert_eq!(refilled, nonbasic);
            let kept = (0..rows).any(|row| nonbasic.keeps(index::Row::from_slot(row)));
            assert!(kept, "{rows} rows, none kept");
            assert!(nonbasic.take_upkeep() > 0);
            assert_eq!(nonbasic.take_upkeep(), 0);
        }
    }

    // A variable that is already where an exchange would put it is an invariant error, not a
    // silent duplicate.
    #[test]
    fn exchanging_a_basic_structural_in_again_is_an_invariant_error() {
        let by_row = sparse::Lines::from_lines([(0..40)
            .map(|column| (index::Var::from_slot(column), 1.0))
            .collect::<Vec<_>>()]);
        let mut nonbasic = Nonbasic::new(&by_row, 40);
        let (column, logical) = (index::Var::from_slot(0), index::Var::from_slot(40));

        assert!(nonbasic.keeps(index::Row::from_slot(0)));
        nonbasic.exchange(column, logical).unwrap();
        assert!(nonbasic.exchange(column, logical).is_err());
    }

    // Equality reads what the slots hold, not only which entries are held: a slot holding the wrong
    // value or variable makes the copy unequal, though the same entries are present.
    #[test]
    fn equality_compares_what_each_slot_holds() {
        let by_row = sparse::Lines::from_lines([(0..40)
            .map(|column| (index::Var::from_slot(column), f64::from(column) + 1.0))
            .collect::<Vec<_>>()]);
        let nonbasic = Nonbasic::new(&by_row, 40);

        let mut valued = nonbasic.clone();
        *valued.value.first_mut().unwrap() = -1.0;
        assert_ne!(valued, nonbasic);

        let mut named = nonbasic.clone();
        named.var.swap(0, 1);
        named.value.swap(0, 1);
        assert_ne!(named, nonbasic);

        let mut reordered = nonbasic.clone();
        reordered.var.swap(0, 1);
        reordered.value.swap(0, 1);
        reordered.holds.swap(0, 1);
        reordered.slot.swap(0, 1);
        assert_eq!(reordered, nonbasic);
    }
}
