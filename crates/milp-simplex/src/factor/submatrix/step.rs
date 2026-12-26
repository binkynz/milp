//! Gaussian elimination step and generation-marked row workspace for [`super::Submatrix`].

use milp_core::index::Key as _;

use crate::{policy, session, slot};

// Marks where each position of a row sits in it.
#[inline]
fn index_row(workspace: &mut super::Workspace, row_line: &[(f64, slot::Position, u32)]) {
    let ws_gen = workspace.generation;
    let ws_entries = workspace.entries.as_mut_slice();
    let (chunks, rem) = row_line.as_chunks::<4>();
    let mut slot = 0_u32;
    for &[(_, e0, _), (_, e1, _), (_, e2, _), (_, e3, _)] in chunks {
        if let Some(cell) = ws_entries.get_mut(e0.slot()) {
            *cell = (ws_gen, slot);
        }
        if let Some(cell) = ws_entries.get_mut(e1.slot()) {
            *cell = (ws_gen, slot + 1);
        }
        if let Some(cell) = ws_entries.get_mut(e2.slot()) {
            *cell = (ws_gen, slot + 2);
        }
        if let Some(cell) = ws_entries.get_mut(e3.slot()) {
            *cell = (ws_gen, slot + 3);
        }
        slot += 4;
    }
    for &(_, entry, _) in rem {
        if let Some(cell) = ws_entries.get_mut(entry.slot()) {
            *cell = (ws_gen, slot);
        }
        slot += 1;
    }
}

impl super::Step {
    pub(crate) fn run(
        &mut self,
        matrix: &mut super::Submatrix,
        maxima: &mut super::Maxima,
        pivot_cell: super::Pivot,
        factors: super::Factors<'_>,
        workspace: &mut super::Workspace,
    ) -> Result<(), session::InvariantError> {
        let super::Pivot { row, position } = pivot_cell;
        let super::Factors { upper, lower } = factors;
        let missing = session::InvariantError { at: &"step::run" };

        self.touched_rows.clear();
        self.touched_columns.clear();
        self.pivot_row_pos.clear();
        self.pivot_row_val.clear();
        self.pivot_row_slot.clear();
        let row_line = matrix.row(row).ok_or(missing)?;
        let row_cap = row_line.len().saturating_sub(1);
        self.pivot_row_pos.reserve(row_cap);
        self.pivot_row_val.reserve(row_cap);
        self.pivot_row_slot.reserve(row_cap);
        let mut pivot = None;
        let mut pivot_row_slot = None;
        for (idx, &(val, col_pos, twin)) in row_line.iter().enumerate() {
            if col_pos == position {
                pivot = Some(val);
                pivot_row_slot = Some(u32::try_from(idx).map_err(|_| missing)?);
            } else {
                self.pivot_row_pos.push(col_pos);
                self.pivot_row_val.push(val);
                self.pivot_row_slot.push(twin);
            }
        }
        let pivot = pivot.ok_or(missing)?;
        let pivot_row_slot = pivot_row_slot.ok_or(missing)?;

        self.pivot_column.clear();
        let col_line = matrix.column(position).ok_or(missing)?;
        self.pivot_column.reserve(col_line.len().saturating_sub(1));
        let mut pivot_col_seen = false;
        for &(r_entry, r_slot) in col_line {
            if r_entry == row {
                if r_slot != pivot_row_slot {
                    return Err(missing);
                }
                pivot_col_seen = true;
            } else {
                self.pivot_column.push((r_entry, r_slot));
            }
        }
        if !pivot_col_seen {
            return Err(missing);
        }

        upper.pivot(row, position, pivot)?;
        let maxima_cols = maxima.columns.values_mut();
        self.touched_columns.reserve(self.pivot_row_pos.len());
        for ((&after, &value), &slot) in self
            .pivot_row_pos
            .iter()
            .zip(&self.pivot_row_val)
            .zip(&self.pivot_row_slot)
        {
            upper.push(row, after, value)?;
            matrix.unlink_column_at(after, slot, row)?;
            super::change_max(maxima_cols, after, value, 0.0)?;
            self.touched_columns.push(after);
        }

        let pivot_column = std::mem::take(&mut self.pivot_column);
        self.touched_rows.reserve(pivot_column.len());
        if self.pivot_row_pos.is_empty() {
            for &(below, slot) in &pivot_column {
                let (entry, _) = matrix.unlink_row_at(below, slot, position)?;
                lower.push(below, entry / pivot);
                self.touched_rows.push(below);
            }
        } else {
            for &(below, slot) in &pivot_column {
                let (entry, _) = matrix.unlink_row_at(below, slot, position)?;
                let multiplier = entry / pivot;
                lower.push(below, multiplier);
                self.update(matrix, maxima_cols, below, multiplier, workspace)?;
                self.touched_rows.push(below);
            }
        }
        self.pivot_column = pivot_column;
        lower.finish(row)?;

        matrix.clear(row, position)
    }

    pub(crate) fn run_row_singleton(
        &mut self,
        matrix: &mut super::Submatrix,
        pivot_cell: super::Pivot,
        pivot: f64,
        factors: super::Factors<'_>,
    ) -> Result<(), session::InvariantError> {
        let super::Pivot { row, position } = pivot_cell;
        let super::Factors { upper, lower } = factors;
        let missing = session::InvariantError {
            at: &"step::run_row_singleton",
        };

        self.touched_rows.clear();
        self.touched_columns.clear();
        upper.pivot(row, position, pivot)?;

        let col_len = matrix.column_length(position).ok_or(missing)?;
        if col_len > 1 {
            self.pivot_column.clear();
            let col_line = matrix.column(position).ok_or(missing)?;
            self.pivot_column.reserve(col_line.len().saturating_sub(1));
            for &item in col_line {
                if item.0 != row {
                    self.pivot_column.push(item);
                }
            }
            self.touched_rows.reserve(self.pivot_column.len());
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
        matrix: &mut super::Submatrix,
        maxima_cols: &mut [f64],
        below: slot::Row,
        multiplier: f64,
        workspace: &mut super::Workspace,
    ) -> Result<(), session::InvariantError> {
        // A pivot row with no entry beyond the pivot changes no row below it; most of a nearly
        // slack basis's rows pivot so, and their rows below can be long.
        if self.pivot_row_pos.is_empty() {
            return Ok(());
        }

        let neg_mult = -multiplier;
        self.drops.clear();
        self.fills.clear();
        if let (&[after], &[value]) = (self.pivot_row_pos.as_slice(), self.pivot_row_val.as_slice())
        {
            self.change_one(matrix, maxima_cols, below, (after, neg_mult * value))?;
        } else {
            self.change_all(matrix, maxima_cols, below, neg_mult, workspace)?;
        }
        for &(after, change) in &self.fills {
            matrix.insert(below, after, change)?;
            super::change_max(maxima_cols, after, 0.0, change)?;
        }

        for &(after, slot) in &self.drops {
            let (in_column, in_row) = match matrix.try_unlink_row_at(below, slot, after)? {
                Some(in_column) => (in_column, 1_u64),
                None => {
                    let (_, in_column, in_row) = matrix.unlink_row(below, after)?;
                    (in_column, in_row)
                }
            };
            matrix.unlink_column_at(after, in_column, below)?;
            self.eliminated = self.eliminated.saturating_add(in_row);
        }
        Ok(())
    }

    // Adds `change` to row `below` at `after`, listing it as a fill or a drop.
    #[inline]
    fn change_one(
        &mut self,
        matrix: &mut super::Submatrix,
        maxima_cols: &mut [f64],
        below: slot::Row,
        (after, change): (slot::Position, f64),
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"step::update",
        };
        let row_line = matrix.rows.line_mut(below).ok_or(missing)?;
        self.eliminated = self
            .eliminated
            .saturating_add(row_line.len() as u64)
            .saturating_add(1);
        if let Some((slot, (entry, _, _))) = row_line
            .iter_mut()
            .enumerate()
            .find(|(_, (_, pos, _))| *pos == after)
        {
            let old = *entry;
            let new = old + change;
            *entry = new;
            super::change_max(maxima_cols, after, old, new)?;
            if new.abs() < policy::ZERO {
                self.drops
                    .push((after, u32::try_from(slot).map_err(|_| missing)?));
            }
        } else if change.abs() >= policy::ZERO {
            self.fills.push((after, change));
        }
        Ok(())
    }

    // Adds the pivot row times `neg_mult` to row `below`, listing its fills and drops.
    #[inline]
    fn change_all(
        &mut self,
        matrix: &mut super::Submatrix,
        maxima_cols: &mut [f64],
        below: slot::Row,
        neg_mult: f64,
        workspace: &mut super::Workspace,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"step::update",
        };
        workspace.begin();
        let row_line = matrix.rows.line_mut(below).ok_or(missing)?;
        self.eliminated = self
            .eliminated
            .saturating_add(row_line.len() as u64)
            .saturating_add(self.pivot_row_pos.len() as u64);
        if row_line.is_empty() {
            for (&after, &value) in self.pivot_row_pos.iter().zip(&self.pivot_row_val) {
                let change = neg_mult * value;
                if change.abs() >= policy::ZERO {
                    self.fills.push((after, change));
                }
            }
            return Ok(());
        }

        index_row(workspace, row_line);
        let ws_gen = workspace.generation;
        let ws_read = workspace.entries.as_slice();
        for (&after, &value) in self.pivot_row_pos.iter().zip(&self.pivot_row_val) {
            let change = neg_mult * value;
            let recalled = ws_read
                .get(after.slot())
                .and_then(|&(mark, slot)| (mark == ws_gen).then_some(slot));

            match recalled {
                Some(slot) => {
                    let (entry, _, _) = row_line.get_mut(slot as usize).ok_or(missing)?;
                    let old = *entry;
                    let new = old + change;
                    *entry = new;

                    super::change_max(maxima_cols, after, old, new)?;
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
        Ok(())
    }
}

impl super::Workspace {
    fn begin(&mut self) {
        match self.generation.checked_add(1) {
            Some(generation) => self.generation = generation,
            None => {
                self.entries.fill((0, 0));
                self.generation = 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::factor::{eta, submatrix, upper};
    use crate::slot;

    #[test]
    fn step_run_rejects_broken_column_twin_link() {
        let mut mat = submatrix::Submatrix::new();
        let mut maxima = submatrix::Maxima::new();
        let mut step = submatrix::Step::new();
        let mut ws = submatrix::Workspace::new();
        let mut up = upper::Upper::new();
        let mut lo = eta::Etas::new();
        mat.reset(2);
        maxima.reset(2);
        ws.reset(2);
        up.reset(2);
        lo.clear();

        let (r0, p0, p1) = (
            slot::Row::from_slot(0),
            slot::Position::from_slot(0),
            slot::Position::from_slot(1),
        );
        mat.insert(r0, p0, 2.0).unwrap();
        mat.insert(r0, p1, 3.0).unwrap();

        // Corrupt the column-side back-slot for (r0, p0) from 0 to 1.
        let col_line = mat.columns.line_mut(p0).unwrap();
        col_line.first_mut().unwrap().1 = 1;

        let res = step.run(
            &mut mat,
            &mut maxima,
            submatrix::Pivot {
                row: r0,
                position: p0,
            },
            submatrix::Factors {
                upper: &mut up,
                lower: &mut lo,
            },
            &mut ws,
        );
        assert!(res.is_err());
    }

    #[test]
    fn try_unlink_row_at_returns_none_on_swapped_slot_and_update_stays_linked() {
        let mut mat = submatrix::Submatrix::new();
        let mut maxima = submatrix::Maxima::new();
        let mut step = submatrix::Step::new();
        let mut ws = submatrix::Workspace::new();
        let mut up = upper::Upper::new();
        let mut lo = eta::Etas::new();
        mat.reset(4);
        maxima.reset(4);
        ws.reset(4);
        up.reset(4);
        lo.clear();

        let (r0, r1) = (slot::Row::from_slot(0), slot::Row::from_slot(1));
        let (p0, p1, p2, p3) = (
            slot::Position::from_slot(0),
            slot::Position::from_slot(1),
            slot::Position::from_slot(2),
            slot::Position::from_slot(3),
        );

        // Pivot row r0 cancels both p1 and p2 in row r1 (two simultaneous drops causing swap-remove
        // to relocate the last entry into the first dropped entry's slot).
        mat.insert(r0, p0, 1.0).unwrap();
        mat.insert(r0, p1, 1.0).unwrap();
        mat.insert(r0, p2, 1.0).unwrap();

        mat.insert(r1, p0, 1.0).unwrap();
        mat.insert(r1, p1, 1.0).unwrap();
        mat.insert(r1, p3, 5.0).unwrap();
        mat.insert(r1, p2, 1.0).unwrap();

        // Direct probe at a mismatched slot returns None cleanly.
        assert_eq!(mat.try_unlink_row_at(r1, 0, p3).unwrap(), None);

        step.run(
            &mut mat,
            &mut maxima,
            submatrix::Pivot {
                row: r0,
                position: p0,
            },
            submatrix::Factors {
                upper: &mut up,
                lower: &mut lo,
            },
            &mut ws,
        )
        .unwrap();

        assert!(mat.linked(4));
        assert_eq!(mat.row_length(r1), Some(1));
        let &(only_val, only_pos, _) = mat.row(r1).unwrap().first().unwrap();
        assert_eq!(only_pos, p3);
        assert_eq!(only_val, 5.0);
    }
}
