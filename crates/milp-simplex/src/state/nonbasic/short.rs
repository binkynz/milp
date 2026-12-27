//! Short rows of the scaled matrix with the entries of their nonbasic structurals in front.

use std::ops::Range;
use std::sync::Arc;

use milp_core::index::Key as _;

use crate::state::partition;
use crate::{policy, session, slot, sparse};

// Every row of fewer than `PRICE_DENSE_ROW` entries, whole: its first `held` entries are those of
// nonbasic structurals, the rest those of basic ones. A variable changing sides swaps its entry
// across that border, found by a scan of the row, which is short.
#[derive(Debug)]
pub(super) struct Rows {
    blocks: Vec<Block>,
    var: Vec<slot::Var>,
    value: Vec<f64>,
    // The side of the border the rows hold each structural on: 0 for a basic one, 1 for a
    // nonbasic one, whichever bound it rests at.
    sides: Vec<i8>,
    columns: Arc<Columns>,
}

#[derive(Clone, Copy, Debug)]
struct Block {
    start: u32,
    held: u32,
    len: u32,
}

// The short rows each structural has an entry in, which no basis change alters.
#[derive(Debug)]
struct Columns {
    start: Vec<u32>,
    row: Vec<slot::Row>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Basic,
    Nonbasic,
}

impl Rows {
    const MISSING: session::InvariantError = session::InvariantError {
        at: &"nonbasic::short",
    };

    // The structurals compared at a time, and the share of them, one in so many, past which a pass
    // over the rows costs less than moving each changed one.
    const CHUNK: usize = 64;
    const PASS_CHANGED: usize = 8;

    // Every structural nonbasic, as on the slack basis.
    pub(super) fn new(by_row: &sparse::Lines<slot::Var, f64>, structurals: u32) -> Rows {
        let mut blocks = Vec::with_capacity(by_row.count() as usize);
        let mut var = Vec::new();
        let mut value = Vec::new();
        for row in 0..by_row.count() {
            let start = u32::try_from(var.len()).unwrap_or(u32::MAX);
            if let Some((vars, values)) = by_row
                .line_slices(row)
                .filter(|(vars, _)| vars.len() < policy::PRICE_DENSE_ROW)
            {
                var.extend_from_slice(vars);
                value.extend_from_slice(values);
            }
            let len = u32::try_from(var.len())
                .unwrap_or(u32::MAX)
                .saturating_sub(start);
            blocks.push(Block {
                start,
                held: len,
                len,
            });
        }
        let columns = Arc::new(Columns::new(&blocks, &var, structurals));
        Rows {
            blocks,
            var,
            value,
            sides: vec![1; structurals as usize],
            columns,
        }
    }

    // The nonbasic entries of a short row, none for a long one.
    #[inline]
    pub(super) fn line(&self, row: slot::Row) -> Option<super::Line<'_>> {
        let block = self.blocks.get(row.slot())?;
        let begin = block.start as usize;
        let end = begin + block.held as usize;

        Some(super::Line {
            vars: self.var.get(begin..end)?,
            values: self.value.get(begin..end)?,
            counted: block.len as usize,
        })
    }

    #[inline]
    pub(super) fn len(&self, row: slot::Row) -> Option<usize> {
        self.blocks.get(row.slot()).map(|block| block.len as usize)
    }

    pub(super) fn exchange(
        &mut self,
        entering: slot::Var,
        leaving: slot::Var,
    ) -> Result<(), session::InvariantError> {
        self.shift(entering, Side::Basic)?;
        self.shift(leaving, Side::Nonbasic)
    }

    // Moves the entries of `var` to `side` of the border in each of its rows; a logical has none.
    fn shift(&mut self, var: slot::Var, side: Side) -> Result<(), session::InvariantError> {
        let Rows {
            blocks,
            var: vars,
            value: values,
            sides,
            columns,
        } = self;
        let Some(held) = sides.get_mut(var.slot()) else {
            return Ok(());
        };
        let moved = i8::from(side == Side::Nonbasic);
        if (*held == 0) == (moved == 0) {
            return Err(Rows::MISSING);
        }
        *held = moved;
        for &row in columns.rows(var) {
            let block = blocks.get_mut(row.slot()).ok_or(Rows::MISSING)?;
            let start = block.start as usize;
            let border = start + block.held as usize;
            let searched = match side {
                Side::Basic => start..border,
                Side::Nonbasic => border..start + block.len as usize,
            };
            let at = searched.start
                + vars
                    .get(searched)
                    .and_then(|line| line.iter().position(|&held| held == var))
                    .ok_or(Rows::MISSING)?;
            let to = match side {
                Side::Basic => {
                    block.held -= 1;
                    border - 1
                }
                Side::Nonbasic => {
                    block.held += 1;
                    border
                }
            };
            vars.swap(at, to);
            values.swap(at, to);
        }
        Ok(())
    }

    // Holds exactly the nonbasic structurals of the partition in front again.
    pub(super) fn refill(
        &mut self,
        partition: &partition::Partition,
    ) -> Result<(), session::InvariantError> {
        self.follow(partition.side_slice())
    }

    // Moves the structurals `sides` has on the other side than the rows do: one at a time, or in a
    // pass over every row when many changed.
    fn follow(&mut self, sides: &[i8]) -> Result<(), session::InvariantError> {
        let sides = sides.get(..self.sides.len()).ok_or(Rows::MISSING)?;
        let changed = Rows::changed(&self.sides, sides);
        if changed.saturating_mul(Rows::PASS_CHANGED) > sides.len() {
            return self.partition(sides);
        }
        let mut left = changed;
        for (base, chunk) in (0_u32..)
            .step_by(Rows::CHUNK)
            .zip(sides.chunks(Rows::CHUNK))
        {
            if left == 0 {
                break;
            }
            let begin = base as usize;
            let held = self
                .sides
                .get(begin..begin + chunk.len())
                .ok_or(Rows::MISSING)?;
            if Rows::changed(held, chunk) == 0 {
                continue;
            }
            for (slot, &side) in (base..).zip(chunk) {
                let held = *self.sides.get(slot as usize).ok_or(Rows::MISSING)?;
                if (held == 0) == (side == 0) {
                    continue;
                }
                let to = if side == 0 {
                    Side::Basic
                } else {
                    Side::Nonbasic
                };
                self.shift(slot::Var::from_slot(slot), to)?;
                left -= 1;
            }
        }
        Ok(())
    }

    fn changed(held: &[i8], sides: &[i8]) -> usize {
        held.iter()
            .zip(sides)
            .map(|(&held, &side)| usize::from((held == 0) != (side == 0)))
            .sum()
    }

    fn partition(&mut self, sides: &[i8]) -> Result<(), session::InvariantError> {
        for block in &mut self.blocks {
            let begin = block.start as usize;
            let mut held = begin;
            for at in begin..begin + block.len as usize {
                let var = *self.var.get(at).ok_or(Rows::MISSING)?;
                // Sides follow no pattern a processor can predict: a basic swaps with itself.
                let nonbasic = *sides.get(var.slot()).ok_or(Rows::MISSING)? != 0;
                let to = std::hint::select_unpredictable(nonbasic, held, at);
                self.var.swap(at, to);
                self.value.swap(at, to);
                held += usize::from(nonbasic);
            }
            block.held = u32::try_from(held - begin).map_err(|_| Rows::MISSING)?;
        }
        for (held, &side) in self.sides.iter_mut().zip(sides) {
            *held = i8::from(side != 0);
        }
        Ok(())
    }

    // Whether a row holds the entries of the matrix's row, those whose variable is nonbasic in
    // front and the rest behind.
    #[cfg(any(test, debug_assertions))]
    pub(super) fn agrees(
        &self,
        row: slot::Row,
        (vars, values): (&[slot::Var], &[f64]),
        partition: &partition::Partition,
    ) -> Result<bool, session::InvariantError> {
        let (mut front, mut behind) = (Vec::new(), Vec::new());
        for (&var, &value) in vars.iter().zip(values) {
            let side = if partition.is_basic(var)? {
                &mut behind
            } else {
                &mut front
            };
            side.push((var, value.to_bits()));
        }
        front.sort_unstable();
        behind.sort_unstable();
        Ok(self.sorted(row) == Some([front, behind]))
    }

    // The entries on each side of a row's border, the front first, in the variables' order.
    fn sorted(&self, row: slot::Row) -> Option<[Vec<(slot::Var, u64)>; 2]> {
        let block = self.blocks.get(row.slot())?;
        let begin = block.start as usize;
        let border = begin + block.held as usize;
        let side = |range: Range<usize>| {
            let (vars, values) = (self.var.get(range.clone())?, self.value.get(range)?);
            let mut held: Vec<_> = vars
                .iter()
                .zip(values)
                .map(|(&var, &value)| (var, value.to_bits()))
                .collect();
            held.sort_unstable();
            Some(held)
        };
        Some([
            side(begin..border)?,
            side(border..begin + block.len as usize)?,
        ])
    }
}

impl Columns {
    fn new(blocks: &[Block], vars: &[slot::Var], structurals: u32) -> Columns {
        let mut start = vec![0_u32; structurals as usize + 1];
        for var in vars {
            if let Some(count) = start.get_mut(var.slot() + 1) {
                *count += 1;
            }
        }
        let mut total = 0_u32;
        for slot in &mut start {
            total += *slot;
            *slot = total;
        }
        let mut cursor = start.clone();
        let mut row = vec![slot::Row::from_slot(0); vars.len()];
        for (slot, block) in (0_u32..).zip(blocks) {
            let begin = block.start as usize;
            for var in vars
                .get(begin..begin + block.len as usize)
                .into_iter()
                .flatten()
            {
                let Some(next) = cursor.get_mut(var.slot()) else {
                    continue;
                };
                if let Some(stored) = row.get_mut(*next as usize) {
                    *stored = slot::Row::from_slot(slot);
                    *next += 1;
                }
            }
        }
        Columns { start, row }
    }

    fn rows(&self, var: slot::Var) -> &[slot::Row] {
        let (Some(&begin), Some(&end)) =
            (self.start.get(var.slot()), self.start.get(var.slot() + 1))
        else {
            return &[];
        };
        self.row.get(begin as usize..end as usize).unwrap_or(&[])
    }
}

// Copying into rows of the same matrix moves only what changed sides since; into others it goes
// field by field, which reuses their buffers.
impl Clone for Rows {
    fn clone(&self) -> Rows {
        Rows {
            blocks: self.blocks.clone(),
            var: self.var.clone(),
            value: self.value.clone(),
            sides: self.sides.clone(),
            columns: Arc::clone(&self.columns),
        }
    }

    fn clone_from(&mut self, source: &Rows) {
        if Arc::ptr_eq(&self.columns, &source.columns) && self.follow(&source.sides).is_ok() {
            return;
        }
        self.blocks.clone_from(&source.blocks);
        self.var.clone_from(&source.var);
        self.value.clone_from(&source.value);
        self.sides.clone_from(&source.sides);
        self.columns = Arc::clone(&source.columns);
    }
}

// The same rows hold the same entries on each side, whatever order the history left them in.
impl PartialEq for Rows {
    fn eq(&self, other: &Rows) -> bool {
        self.blocks.len() == other.blocks.len()
            && (0_u32..).zip(&self.blocks).all(|(row, _)| {
                let row = slot::Row::from_slot(row);
                self.sorted(row) == other.sorted(row)
            })
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::state::nonbasic::short;
    use crate::state::partition;
    use crate::{slot, sparse};

    // One row over four structurals.
    fn matrix() -> sparse::Lines<slot::Var, f64> {
        sparse::Lines::from_lines([(0..4)
            .map(|column| (slot::Var::from_slot(column), f64::from(column) + 1.0))
            .collect::<Vec<_>>()])
    }

    // The entries of basic structurals are read again once they turn nonbasic, so a wrong one is
    // found while it is still behind the border.
    #[test]
    fn a_wrong_entry_behind_the_border_neither_agrees_nor_is_equal() {
        let by_row = matrix();
        let row = slot::Row::from_slot(0);
        let line = by_row.line_slices(0).unwrap();
        let mut partition = partition::Partition::slack(4, 1);
        partition
            .exchange(
                slot::Position::from_slot(0),
                slot::Var::from_slot(1),
                partition::Status::Lower,
            )
            .unwrap();
        let mut rows = short::Rows::new(&by_row, 4);
        rows.refill(&partition).unwrap();
        assert!(rows.agrees(row, line, &partition).unwrap());

        let mut valued = rows.clone();
        *valued.value.last_mut().unwrap() = -1.0;
        let mut named = rows.clone();
        *named.var.last_mut().unwrap() = slot::Var::from_slot(0);
        for wrong in [valued, named] {
            assert!(!wrong.agrees(row, line, &partition).unwrap());
            assert_ne!(wrong, rows);
        }
    }

    // A pass over every row and a move of one structural record a side alike, though the
    // partition tells the two bounds apart.
    #[test]
    fn a_nonbasic_side_is_recorded_alike_at_either_bound() {
        let mut rows = short::Rows::new(&matrix(), 4);
        rows.follow(&[-1, 0, 1, 0]).unwrap();
        assert_eq!(rows.sides, [1, 0, 1, 0]);
        rows.follow(&[1, 0, -1, 0]).unwrap();
        assert_eq!(rows.sides, [1, 0, 1, 0]);

        rows.partition(&[-1, 0, -1, -1]).unwrap();
        assert_eq!(rows.sides, [1, 0, 1, 1]);
        rows.shift(slot::Var::from_slot(1), short::Side::Nonbasic)
            .unwrap();
        assert_eq!(rows.sides, [1; 4]);
    }
}
