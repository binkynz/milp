//! Row-wise PRICE over the nonbasic part of each row.
//!
//! Long rows, of at least PRICE_DENSE_ROW entries, find an entry by index and short ones by a scan; both follow every basis change, refill, repair, append and hot-start copy, with a debug cross-check against the partition.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - Robert E. Bixby (2002). Solving real-world linear programs: a decade and more of progress. Operations Research 50(1):3-15.

mod short;

use std::sync::Arc;

use milp_core::index::Key as _;

use crate::state::partition;
use crate::{counter, policy, session};
use crate::{slot, sparse};

// The rows of the scaled matrix over the nonbasic structurals alone, which PRICE reads instead of
// every entry of a row and discarding the basic ones. A row of at least `PRICE_DENSE_ROW` entries
// is kept here, a shorter one in `short`. A kept row holds its nonbasic entries at the front of a
// block of its full length; an entry leaves by moving the block's last into its slot, so a
// variable changing sides costs its entries. The order within a row changes as entries come and
// go: PRICE adds each variable's terms in the order of the rows of ρ_r, and the pattern of α_r is
// tidied after, so that order changes no bit. The work counted is that of the kept rows alone: a
// short row counts its whole length when priced and nothing when it changes or is copied.
#[derive(Debug)]
pub(crate) struct Nonbasic {
    mode: ActivityMode,
    rows: Vec<RowBlock>,
    pool: BlockPool,
    entries: Vec<MatrixEntry>,
    columns: Arc<ColumnMap>,
    sides: Vec<i8>,
    short: short::Rows,
    upkeep: u64,
}

/// The nonbasic entries of a row, in no particular order.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Line<'a> {
    pub(crate) vars: &'a [slot::Var],
    pub(crate) values: &'a [f64],
    /// The entries pricing the row counts, as [`Nonbasic::row_len`] gives them.
    pub(crate) counted: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActivityMode {
    Empty,
    Active,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowKept {
    Skipped,
    Kept,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RowBlock {
    kept: RowKept,
    start: u32,
    held: u32,
}

#[derive(Clone, Debug, Default)]
struct BlockPool {
    var: Vec<slot::Var>,
    value: Vec<f64>,
    holds: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
struct MatrixEntry {
    row: slot::Row,
    value: f64,
    slot: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ColumnMap {
    start: Vec<u32>,
    entries: Vec<u32>,
}

impl ColumnMap {
    // The pool entries of each structural, whose variables `vars` lists.
    fn of(vars: &[slot::Var], structurals: u32) -> ColumnMap {
        let mut start = vec![0_u32; structurals as usize + 1];
        for var in vars {
            if let Some(count) = start.get_mut(var.slot() + 1) {
                *count += 1;
            }
        }
        let mut running = 0_u32;
        for slot in &mut start {
            running += *slot;
            *slot = running;
        }
        let mut cursor = start.clone();
        let mut entries = vec![0_u32; vars.len()];
        for (entry, var) in (0_u32..).zip(vars) {
            let Some(next) = cursor.get_mut(var.slot()) else {
                continue;
            };
            if let Some(stored) = entries.get_mut(*next as usize) {
                *stored = entry;
                *next += 1;
            }
        }
        ColumnMap { start, entries }
    }
}

// Each row's block of the pool, with one past the last, and the entries they hold in all.
fn kept_blocks(by_row: &sparse::Lines<slot::Var, f64>, kept: &[RowKept]) -> (Vec<RowBlock>, u32) {
    let mut total = 0_u32;
    let mut rows = Vec::with_capacity(kept.len().saturating_add(1));
    for (row, &row_kept) in (0_u32..).zip(kept) {
        let length = if row_kept == RowKept::Kept {
            u32::try_from(by_row.length(row).unwrap_or(0)).unwrap_or(u32::MAX)
        } else {
            0
        };
        rows.push(RowBlock {
            kept: row_kept,
            start: total,
            held: length,
        });
        total = total.saturating_add(length);
    }
    rows.push(RowBlock {
        kept: RowKept::Skipped,
        start: total,
        held: 0,
    });
    (rows, total)
}

impl Nonbasic {
    const ABSENT: u32 = u32::MAX;

    // Every structural nonbasic, as on the slack basis. The matrix's own offsets are in range by
    // construction, so a miss here can only skip an entry, which `agrees` would report.
    pub(crate) fn new(by_row: &sparse::Lines<slot::Var, f64>, structurals: u32) -> Nonbasic {
        let row_count = by_row.count();
        let short = short::Rows::new(by_row, structurals);
        let kept: Vec<RowKept> = (0..row_count)
            .map(|row| {
                if by_row.length(row).unwrap_or(0) >= policy::PRICE_DENSE_ROW {
                    RowKept::Kept
                } else {
                    RowKept::Skipped
                }
            })
            .collect();
        if !kept.contains(&RowKept::Kept) {
            let rows = kept
                .into_iter()
                .map(|kept| RowBlock {
                    kept,
                    start: 0,
                    held: 0,
                })
                .collect();
            return Nonbasic {
                mode: ActivityMode::Empty,
                rows,
                pool: BlockPool::default(),
                entries: Vec::new(),
                columns: Arc::new(ColumnMap::default()),
                sides: Vec::new(),
                short,
                upkeep: 0,
            };
        }
        let (rows, total) = kept_blocks(by_row, &kept);
        let mut pool_var = Vec::with_capacity(total as usize);
        let mut pool_value = Vec::with_capacity(total as usize);
        let mut pool_holds = Vec::with_capacity(total as usize);
        let mut entries = Vec::with_capacity(total as usize);
        for (row_idx, &row_kept) in (0..row_count).zip(&kept) {
            if row_kept != RowKept::Kept {
                continue;
            }
            for (var, value) in by_row.line(row_idx).into_iter().flatten() {
                let entry_idx = u32::try_from(entries.len()).unwrap_or(u32::MAX);
                pool_var.push(var);
                pool_value.push(value);
                pool_holds.push(entry_idx);
                entries.push(MatrixEntry {
                    row: slot::Row::from_slot(row_idx),
                    value,
                    slot: entry_idx,
                });
            }
        }

        let columns = ColumnMap::of(&pool_var, structurals);
        Nonbasic {
            mode: ActivityMode::Active,
            rows,
            pool: BlockPool {
                var: pool_var,
                value: pool_value,
                holds: pool_holds,
            },
            entries,
            columns: Arc::new(columns),
            sides: vec![1; structurals as usize],
            short,
            upkeep: 0,
        }
    }

    pub(crate) fn keeps(&self, row: slot::Row) -> bool {
        self.mode == ActivityMode::Active
            && self
                .rows
                .get(row.slot())
                .is_some_and(|block| block.kept == RowKept::Kept)
    }

    // The entries pricing a row counts: the nonbasic ones of a kept row, all of a short one.
    pub(crate) fn row_len(&self, row: slot::Row) -> Option<usize> {
        if self.keeps(row) {
            self.rows.get(row.slot()).map(|block| block.held as usize)
        } else {
            self.short.len(row)
        }
    }

    pub(crate) fn line(&self, row: slot::Row) -> Option<Line<'_>> {
        if !self.keeps(row) {
            return self.short.line(row);
        }
        let block = self.rows.get(row.slot())?;
        let begin = block.start as usize;
        let end = begin + block.held as usize;

        Some(Line {
            vars: self.pool.var.get(begin..end)?,
            values: self.pool.value.get(begin..end)?,
            counted: block.held as usize,
        })
    }

    const CHUNK: usize = 64;
    const PASS_CHANGED: usize = 8;

    // Holds exactly the nonbasic structurals of the partition again, updating only changed
    // structurals when few differ from `self.sides`. Returns the kept-row entries moved.
    pub(crate) fn refill(
        &mut self,
        partition: &partition::Partition,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"nonbasic::refill",
        };
        self.short.refill(partition)?;
        if self.mode == ActivityMode::Empty {
            return Ok(0);
        }
        let target_sides = partition
            .side_slice()
            .get(..self.sides.len())
            .ok_or(missing)?;
        let before = self.upkeep;
        let changed = self
            .sides
            .iter()
            .zip(target_sides)
            .filter(|&(&held, &side)| (held == 0) != (side == 0))
            .count();
        if changed == 0 {
            return Ok(0);
        }
        if changed.saturating_mul(Nonbasic::PASS_CHANGED) > target_sides.len() {
            for block in &mut self.rows {
                block.held = 0;
            }
            for entry in &mut self.entries {
                entry.slot = Nonbasic::ABSENT;
            }
            self.sides.fill(0);
            for slot in 0..self.structurals() {
                if *target_sides.get(slot as usize).ok_or(missing)? != 0 {
                    self.insert(slot::Var::from_slot(slot))?;
                }
            }
            let cleared = u64::try_from(self.rows.len().saturating_add(self.entries.len()))
                .unwrap_or(u64::MAX);
            self.upkeep = self.upkeep.saturating_add(cleared);
            return Ok(self.upkeep.saturating_sub(before));
        }
        let (mut removed, mut to_insert) = (0_usize, Vec::new());
        for (base, chunk) in (0_u32..)
            .step_by(Nonbasic::CHUNK)
            .zip(target_sides.chunks(Nonbasic::CHUNK))
        {
            let begin = base as usize;
            let held = self.sides.get(begin..begin + chunk.len()).ok_or(missing)?;
            if held.iter().zip(chunk).all(|(&h, &s)| (h == 0) == (s == 0)) {
                continue;
            }
            for (slot, &side) in (base..).zip(chunk) {
                let h = *self.sides.get(slot as usize).ok_or(missing)?;
                if (h == 0) == (side == 0) {
                    continue;
                }
                let var = slot::Var::from_slot(slot);
                if side == 0 {
                    self.remove(var)?;
                    removed += 1;
                } else {
                    to_insert.push(var);
                }
            }
            if removed + to_insert.len() == changed {
                break;
            }
        }
        for var in to_insert {
            self.insert(var)?;
        }
        Ok(self.upkeep.saturating_sub(before))
    }

    // The entering variable becomes basic and the leaving one nonbasic; logicals hold no entries.
    pub(crate) fn exchange(
        &mut self,
        entering: slot::Var,
        leaving: slot::Var,
    ) -> Result<(), session::InvariantError> {
        self.short.exchange(entering, leaving)?;
        if self.mode == ActivityMode::Empty {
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
        if self.mode == ActivityMode::Empty {
            self.upkeep = 0;
            return;
        }
        self.upkeep = self.held_through(rows);
    }

    // Adds the upkeep that refills over the models of each of `models` leading rows would count,
    // from the entries the rows hold now.
    pub(crate) fn refilled_over(&mut self, models: std::ops::Range<usize>) {
        if self.mode == ActivityMode::Empty {
            return;
        }
        let mut model = self.held_through(models.start);
        let mut over: u64 = 0;
        for row in models {
            over = over.saturating_add(model);
            model =
                model.saturating_add(self.rows.get(row).map_or(0, |block| u64::from(block.held)));
        }
        self.upkeep = self.upkeep.saturating_add(over);
    }

    // The entries the leading `rows` rows hold.
    fn held_through(&self, rows: usize) -> u64 {
        self.rows
            .iter()
            .take(rows)
            .map(|block| u64::from(block.held))
            .sum()
    }

    // Same as `refill`, but restores the previous `upkeep` so callers charging the returned count
    // directly via `owe_copied` (such as `resume_hold`) never double-charge or disturb pending
    // pivot upkeep.
    pub(crate) fn refill_without_upkeep(
        &mut self,
        partition: &partition::Partition,
    ) -> Result<u64, session::InvariantError> {
        let saved = self.upkeep;
        let result = self.refill(partition);
        self.upkeep = saved;
        result
    }

    // Adds `held_through(rows)` on top of pending upkeep without clearing prior pivot work.
    pub(crate) fn add_held_through(&mut self, rows: usize) {
        if self.mode == ActivityMode::Active {
            self.upkeep = self.upkeep.saturating_add(self.held_through(rows));
        }
    }

    pub(crate) fn pending_upkeep(&self) -> u64 {
        self.upkeep
    }

    // Upper bound on entries a single `refill` can charge (full-rebuild fallback clears
    // `rows.len() + entries.len()` and inserts at most `entries.len()`).
    pub(crate) fn kept_entries(&self) -> u64 {
        if self.mode == ActivityMode::Empty {
            return 0;
        }
        u64::try_from(
            self.rows
                .len()
                .saturating_add(self.entries.len().saturating_mul(2)),
        )
        .unwrap_or(u64::MAX)
    }

    pub(crate) fn take_upkeep(&mut self) -> u64 {
        std::mem::take(&mut self.upkeep)
    }

    pub(crate) fn clear_upkeep(&mut self) {
        self.upkeep = 0;
    }

    // The entries a full copy of the kept rows writes: their blocks, the pooled entries, the matrix
    // entries, the column map (for fresh rebuilds), and the side flags.
    pub(crate) fn footprint(&self) -> u64 {
        counter::copied([
            self.rows.len(),
            self.pool.var.len(),
            self.pool.value.len(),
            self.pool.holds.len(),
            self.entries.len(),
            self.columns.start.len(),
            self.columns.entries.len(),
            self.sides.len(),
        ])
    }

    // Whether a row holds exactly the entries of the matrix's row whose variable is nonbasic.
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn agrees(
        &self,
        row: slot::Row,
        by_row: &sparse::Lines<slot::Var, f64>,
        partition: &partition::Partition,
    ) -> Result<bool, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"nonbasic::agrees",
        };
        let line = u32::try_from(row.slot()).map_err(|_| missing)?;
        if !self.keeps(row) {
            let line = by_row.line_slices(line).ok_or(missing)?;
            return self.short.agrees(row, line, partition);
        }
        let line_entries = by_row.line(line).ok_or(missing)?;
        let block = self.rows.get(row.slot()).ok_or(missing)?;
        let begin = block.start;
        let next_row = row.slot().checked_add(1).ok_or(missing)?;
        let end = self.rows.get(next_row).ok_or(missing)?.start;
        let held = block.held;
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
            let slot = self.entries.get(entry as usize).ok_or(missing)?.slot;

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
            if self.pool.holds.get(slot) != Some(&entry)
                || self.pool.var.get(slot) != Some(&var)
                || self.pool.value.get(slot).map(|v| v.to_bits()) != Some(value.to_bits())
            {
                return Ok(false);
            }
            expected_held += 1;
        }

        Ok(count == end.saturating_sub(begin) && expected_held == held)
    }

    fn structurals(&self) -> u32 {
        u32::try_from(self.columns.start.len().saturating_sub(1)).unwrap_or(u32::MAX)
    }

    fn insert(&mut self, var: slot::Var) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"nonbasic::insert",
        };
        let (begin, end) = Nonbasic::span(&self.columns.start, var).ok_or(missing)?;

        for at in begin..end {
            let entry_idx = *self.columns.entries.get(at).ok_or(missing)?;
            let entry = self.entries.get_mut(entry_idx as usize).ok_or(missing)?;
            let block = self.rows.get_mut(entry.row.slot()).ok_or(missing)?;
            let slot = block.start + block.held;
            block.held += 1;

            if entry.slot != Nonbasic::ABSENT {
                return Err(missing);
            }
            entry.slot = slot;
            let entry_value = entry.value;
            *self.pool.var.get_mut(slot as usize).ok_or(missing)? = var;
            *self.pool.value.get_mut(slot as usize).ok_or(missing)? = entry_value;
            *self.pool.holds.get_mut(slot as usize).ok_or(missing)? = entry_idx;
        }
        *self.sides.get_mut(var.slot()).ok_or(missing)? = 1;
        self.upkeep = self.upkeep.saturating_add((end - begin) as u64);
        Ok(())
    }

    fn remove(&mut self, var: slot::Var) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"nonbasic::remove",
        };
        let (begin, end) = Nonbasic::span(&self.columns.start, var).ok_or(missing)?;

        for at in begin..end {
            let entry_idx = *self.columns.entries.get(at).ok_or(missing)?;
            let (entry_row, slot) = {
                let entry = self.entries.get_mut(entry_idx as usize).ok_or(missing)?;
                (
                    entry.row,
                    std::mem::replace(&mut entry.slot, Nonbasic::ABSENT),
                )
            };
            let block = self.rows.get_mut(entry_row.slot()).ok_or(missing)?;
            block.held = block.held.checked_sub(1).ok_or(missing)?;
            let last = block.start + block.held;
            if slot == Nonbasic::ABSENT || slot > last {
                return Err(missing);
            }

            let moved = *self.pool.holds.get(last as usize).ok_or(missing)?;
            let moved_var = *self.pool.var.get(last as usize).ok_or(missing)?;
            let moved_value = *self.pool.value.get(last as usize).ok_or(missing)?;
            *self.pool.holds.get_mut(slot as usize).ok_or(missing)? = moved;
            *self.pool.var.get_mut(slot as usize).ok_or(missing)? = moved_var;
            *self.pool.value.get_mut(slot as usize).ok_or(missing)? = moved_value;
            if moved != entry_idx {
                self.entries.get_mut(moved as usize).ok_or(missing)?.slot = slot;
            }
        }
        *self.sides.get_mut(var.slot()).ok_or(missing)? = 0;
        self.upkeep = self.upkeep.saturating_add((end - begin) as u64);
        Ok(())
    }

    // What the slot of a held matrix entry holds: its variable, its value's bits and whether it
    // points back at the entry; None while the entry is absent.
    fn content(&self, entry: usize) -> Option<SlotContent> {
        let slot = self.entries.get(entry)?.slot;
        if slot == Nonbasic::ABSENT {
            return None;
        }
        let slot = slot as usize;

        Some(SlotContent {
            var: self.pool.var.get(slot).copied(),
            value_bits: self.pool.value.get(slot).map(|value| value.to_bits()),
            points_back: self.pool.holds.get(slot).map(|&held| held as usize) == Some(entry),
        })
    }

    fn span(column_start: &[u32], var: slot::Var) -> Option<(usize, usize)> {
        let begin = *column_start.get(var.slot())? as usize;
        let end = *column_start.get(var.slot() + 1)? as usize;

        Some((begin, end))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlotContent {
    var: Option<slot::Var>,
    value_bits: Option<u64>,
    points_back: bool,
}

// The same rows hold the same entries with the same contents, whatever order the history left
// them in: per matrix entry, the variable and value its slot holds and whether that slot points
// back at it, or nothing while it is absent.
impl PartialEq for Nonbasic {
    fn eq(&self, other: &Nonbasic) -> bool {
        self.mode == other.mode
            && self.rows == other.rows
            && self.entries.len() == other.entries.len()
            && self
                .entries
                .iter()
                .zip(&other.entries)
                .all(|(a, b)| a.row == b.row && a.value.to_bits() == b.value.to_bits())
            && self.columns == other.columns
            && self.sides == other.sides
            && self.short == other.short
            && (0..self.entries.len()).all(|entry| self.content(entry) == other.content(entry))
    }
}

// Field by field, so that copying into an existing value reuses its buffers. The upkeep is the
// engine's own work, drained after every operation, and is not copied.
impl Clone for Nonbasic {
    fn clone(&self) -> Nonbasic {
        Nonbasic {
            mode: self.mode,
            rows: self.rows.clone(),
            pool: self.pool.clone(),
            entries: self.entries.clone(),
            columns: Arc::clone(&self.columns),
            sides: self.sides.clone(),
            short: self.short.clone(),
            upkeep: 0,
        }
    }

    fn clone_from(&mut self, source: &Nonbasic) {
        self.mode = source.mode;
        self.rows.clone_from(&source.rows);
        self.pool.var.clone_from(&source.pool.var);
        self.pool.value.clone_from(&source.pool.value);
        self.pool.holds.clone_from(&source.pool.holds);
        self.entries.clone_from(&source.entries);
        if !Arc::ptr_eq(&self.columns, &source.columns) {
            self.columns = Arc::clone(&source.columns);
        }
        self.sides.clone_from(&source.sides);
        self.short.clone_from(&source.short);
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::state::{nonbasic, partition};
    use crate::{slot, sparse};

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
    ) -> sparse::Lines<slot::Var, f64> {
        sparse::Lines::from_lines((0..rows).map(|_| {
            let mut columns: Vec<u32> = (0..rng.below(width + 1))
                .map(|_| rng.below(structurals))
                .collect();
            columns.sort_unstable();
            columns.dedup();
            columns
                .into_iter()
                .map(|column| (slot::Var::from_slot(column), f64::from(rng.below(7)) - 3.0))
                .collect::<Vec<_>>()
        }))
    }

    fn agrees_everywhere(
        nonbasic: &nonbasic::Nonbasic,
        by_row: &sparse::Lines<slot::Var, f64>,
        partition: &partition::Partition,
    ) -> bool {
        (0..by_row.count()).all(|row| {
            nonbasic
                .agrees(slot::Row::from_slot(row), by_row, partition)
                .unwrap()
        })
    }

    // Random pivots between structurals and logicals keep every row, long or short, holding exactly
    // its nonbasic entries, and a refill from the partition holds the same entries as the history
    // did.
    #[test]
    fn exchanges_keep_the_rows_of_the_nonbasic_structurals() {
        let mut rng = Rng(3);
        for (rows, structurals, width) in [(5, 50, 80), (40, 90, 60), (60, 70, 70), (50, 80, 20)] {
            let by_row = matrix(&mut rng, rows, structurals, width);
            let mut partition = partition::Partition::slack(structurals, rows);
            let mut nb = nonbasic::Nonbasic::new(&by_row, structurals);
            assert!(agrees_everywhere(&nb, &by_row, &partition));

            for _ in 0..400 {
                let position = slot::Position::from_slot(rng.below(rows));
                let entering = slot::Var::from_slot(rng.below(structurals + rows));
                if partition.is_basic(entering).unwrap() {
                    continue;
                }
                let leaving = partition
                    .exchange(position, entering, partition::Status::Lower)
                    .unwrap();
                nb.exchange(entering, leaving).unwrap();
                assert!(agrees_everywhere(&nb, &by_row, &partition));
            }

            // Refilled over every row, then along a few changes, then copied back over those.
            let mut refilled = nonbasic::Nonbasic::new(&by_row, structurals);
            let _ = refilled.refill(&partition).unwrap();
            assert!(agrees_everywhere(&refilled, &by_row, &partition));
            assert_eq!(refilled, nb);
            let held = refilled.clone();
            let entering = (0..structurals + rows)
                .map(slot::Var::from_slot)
                .find(|&var| !partition.is_basic(var).unwrap())
                .unwrap();
            let mut moved = partition.clone();
            moved
                .exchange(
                    slot::Position::from_slot(0),
                    entering,
                    partition::Status::Lower,
                )
                .unwrap();
            let _ = refilled.refill(&moved).unwrap();
            assert!(agrees_everywhere(&refilled, &by_row, &moved));
            refilled.clone_from(&held);
            assert!(agrees_everywhere(&refilled, &by_row, &partition));
            let kept = (0..rows).any(|row| nb.keeps(slot::Row::from_slot(row)));
            assert_eq!(kept, width >= 60, "{rows} rows of up to {width}");
            assert_eq!(nb.take_upkeep() > 0, kept);
            assert_eq!(nb.take_upkeep(), 0);
        }
    }

    // A variable that is already where an exchange would put it is an invariant error, not a
    // silent duplicate.
    #[test]
    fn exchanging_a_basic_structural_in_again_is_an_invariant_error() {
        for width in [4, 40] {
            let by_row = sparse::Lines::from_lines([(0..width)
                .map(|column| (slot::Var::from_slot(column), 1.0))
                .collect::<Vec<_>>()]);
            let mut nb = nonbasic::Nonbasic::new(&by_row, width);
            let (column, logical) = (slot::Var::from_slot(0), slot::Var::from_slot(width));

            assert_eq!(nb.keeps(slot::Row::from_slot(0)), width == 40);
            nb.exchange(column, logical).unwrap();
            assert!(nb.exchange(column, logical).is_err());
            nb.exchange(logical, column).unwrap();
            assert!(nb.exchange(logical, column).is_err());
        }
    }

    // A short row counts its whole length when priced, however few of its entries are nonbasic,
    // and its changes count no upkeep.
    #[test]
    fn a_short_row_counts_its_whole_length_and_no_upkeep() {
        let by_row = sparse::Lines::from_lines([(0..4)
            .map(|column| (slot::Var::from_slot(column), 1.0))
            .collect::<Vec<_>>()]);
        let mut nb = nonbasic::Nonbasic::new(&by_row, 4);
        let row = slot::Row::from_slot(0);

        nb.exchange(slot::Var::from_slot(1), slot::Var::from_slot(4))
            .unwrap();
        let line = nb.line(row).unwrap();
        assert_eq!(
            (line.vars.len(), line.values.len(), line.counted),
            (3, 3, 4)
        );
        assert!(!line.vars.contains(&slot::Var::from_slot(1)));
        assert_eq!(nb.row_len(row), Some(4));
        assert_eq!(nb.take_upkeep(), 0);
    }

    // Equality reads what the slots hold, not only which entries are held: a slot holding the wrong
    // value or variable makes the copy unequal, though the same entries are present.
    #[test]
    fn equality_compares_what_each_slot_holds() {
        let by_row = sparse::Lines::from_lines([(0..40)
            .map(|column| (slot::Var::from_slot(column), f64::from(column) + 1.0))
            .collect::<Vec<_>>()]);
        let nb = nonbasic::Nonbasic::new(&by_row, 40);

        let mut valued = nb.clone();
        *valued.pool.value.first_mut().unwrap() = -1.0;
        assert_ne!(valued, nb);

        let mut named = nb.clone();
        named.pool.var.swap(0, 1);
        named.pool.value.swap(0, 1);
        assert_ne!(named, nb);

        let mut reordered = nb.clone();
        reordered.pool.var.swap(0, 1);
        reordered.pool.value.swap(0, 1);
        reordered.pool.holds.swap(0, 1);
        let s0 = reordered.entries.first().unwrap().slot;
        let s1 = reordered.entries.get(1).unwrap().slot;
        reordered.entries.get_mut(0).unwrap().slot = s1;
        reordered.entries.get_mut(1).unwrap().slot = s0;
        assert_eq!(reordered, nb);
    }
}
