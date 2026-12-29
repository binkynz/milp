//! O(1) swap-remove structural mutations, row replacement, variable fixing, and empty-row
//! terminalization for [`PresolveState`].

use milp_core::domain::{Endpoint, Interval};
use milp_core::index::IndexVec;
use milp_exact::wide::Wide;

use super::{ColEntry, PresolveState, RowEntry};
use crate::presolve::PresolveTerminal;
use crate::presolve::activity::term_pair;
use crate::presolve::basis_map::BasisMap;
use crate::presolve::ops::RecoveryOp;
use crate::presolve::postsolve::Postsolve;
use crate::types::{BoundError, Coeff, Error, LpCol, LpRow};

impl PresolveState {
    fn detach_col_entry(&mut self, col: LpCol, col_pos: usize) -> Result<(), Error> {
        let col_vec = self.by_col.get_mut(col).ok_or(Error::DimensionMismatch)?;
        let _removed = col_vec.swap_remove(col_pos);
        if let Some(moved) = col_vec.get(col_pos).copied() {
            let new_pos =
                crate::types::checked_u32(col_pos, milp_core::index::TableKind::Nonzeros)?;
            if let Some(row_slot) = self
                .by_row
                .get_mut(moved.row)
                .and_then(|v| v.get_mut(moved.row_pos as usize))
            {
                row_slot.col_pos = new_pos;
            }
        }
        Ok(())
    }

    fn detach_row_entry(&mut self, row: LpRow, row_pos: usize) -> Result<(), Error> {
        let row_vec = self.by_row.get_mut(row).ok_or(Error::DimensionMismatch)?;
        let _removed = row_vec.swap_remove(row_pos);
        if let Some(moved) = row_vec.get(row_pos).copied() {
            let new_pos =
                crate::types::checked_u32(row_pos, milp_core::index::TableKind::Nonzeros)?;
            if let Some(col_slot) = self
                .by_col
                .get_mut(moved.col)
                .and_then(|v| v.get_mut(moved.col_pos as usize))
            {
                col_slot.row_pos = new_pos;
            }
        }
        Ok(())
    }

    pub(in crate::presolve) fn deactivate_row(&mut self, row: LpRow) -> Result<(), Error> {
        if !self.active_rows.remove(row) {
            return Ok(());
        }
        self.active_row_count = self.active_row_count.saturating_sub(1);
        let removed = std::mem::take(self.by_row.get_mut(row).ok_or(Error::DimensionMismatch)?);
        self.active_nnz = self.active_nnz.saturating_sub(removed.len());
        for entry in removed {
            self.detach_col_entry(entry.col, entry.col_pos as usize)?;
        }
        Ok(())
    }

    pub(in crate::presolve) fn deactivate_col(&mut self, col: LpCol) -> Result<(), Error> {
        if !self.active_cols.remove(col) {
            return Ok(());
        }
        self.active_col_count = self.active_col_count.saturating_sub(1);
        let bounds = self.var_bounds(col)?;
        let removed = std::mem::take(self.by_col.get_mut(col).ok_or(Error::DimensionMismatch)?);
        self.active_nnz = self.active_nnz.saturating_sub(removed.len());
        for entry in removed {
            let (lo, hi) = term_pair(entry.coeff, bounds);
            self.cache.apply_term(entry.row, lo, hi, false)?;
            self.detach_row_entry(entry.row, entry.row_pos as usize)?;
            self.mark_row_dirty(entry.row);
        }
        Ok(())
    }

    pub(in crate::presolve) fn can_shift_row(
        &self,
        row: LpRow,
        shift: i128,
    ) -> Result<Option<Interval<Coeff>>, Error> {
        let iv = self.row_bounds(row)?;
        let shift_end = |ep: Endpoint<Coeff>| match ep {
            Endpoint::Unbounded => Some(Endpoint::Unbounded),
            Endpoint::Finite(v) => i128::from(v.get())
                .checked_sub(shift)
                .and_then(|n| i64::try_from(n).ok())
                .and_then(Coeff::from_non_min)
                .map(Endpoint::Finite),
        };
        let (Some(lo), Some(hi)) = (shift_end(*iv.lower()), shift_end(*iv.upper())) else {
            return Ok(None);
        };
        Ok(Interval::new(lo, hi).ok())
    }

    pub(in crate::presolve) fn try_fix_col(
        &mut self,
        col: LpCol,
        value: Coeff,
    ) -> Result<bool, Error> {
        if !self.active_cols.contains(col) {
            return Ok(false);
        }
        let entries = self.active_col_entries(col)?;
        let mut new_bounds = Vec::with_capacity(entries.len());
        for &(row, coeff) in &entries {
            let shift = i128::from(coeff.get()) * i128::from(value.get());
            let Some(shifted) = self.can_shift_row(row, shift)? else {
                return Ok(false);
            };
            new_bounds.push((row, shifted));
        }
        let min_obj_val = self.min_obj(col)?;
        let obj_shift = Wide::from_i128(i128::from(min_obj_val.get()) * i128::from(value.get()));
        if !self.add_obj_offset(obj_shift) {
            return Ok(false);
        }
        for (row, shifted) in new_bounds {
            self.set_row_bounds(row, shifted)?;
        }
        self.deactivate_col(col)?;
        let fixed = Interval::new(Endpoint::Finite(value), Endpoint::Finite(value))
            .map_err(|_| Error::InvalidBound(BoundError::Inverted))?;
        *self
            .var_bounds
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = fixed;
        self.ops.push(RecoveryOp::FixCol {
            col,
            value,
            min_obj: min_obj_val,
            col_entries: entries,
        });
        Ok(true)
    }

    pub(in crate::presolve) fn replace_row(
        &mut self,
        row: LpRow,
        new_bounds: Interval<Coeff>,
        mut new_entries: Vec<(LpCol, Coeff)>,
    ) -> Result<(), Error> {
        new_entries.retain(|&(c, v)| self.active_cols.contains(c) && !v.is_zero());
        new_entries.sort_unstable_by_key(|&(c, _)| c);
        let old = std::mem::take(self.by_row.get_mut(row).ok_or(Error::DimensionMismatch)?);
        self.active_nnz = self.active_nnz.saturating_sub(old.len());
        for entry in old {
            self.detach_col_entry(entry.col, entry.col_pos as usize)?;
        }
        let mut row_vec = Vec::with_capacity(new_entries.len());
        for &(col, coeff) in &new_entries {
            let col_vec = self.by_col.get_mut(col).ok_or(Error::DimensionMismatch)?;
            let row_pos =
                crate::types::checked_u32(row_vec.len(), milp_core::index::TableKind::Nonzeros)?;
            let col_pos =
                crate::types::checked_u32(col_vec.len(), milp_core::index::TableKind::Nonzeros)?;
            row_vec.push(RowEntry {
                col,
                coeff,
                col_pos,
            });
            col_vec.push(ColEntry {
                row,
                coeff,
                row_pos,
            });
        }
        self.active_nnz = self.active_nnz.saturating_add(row_vec.len());
        *self
            .row_bounds
            .get_mut(row)
            .ok_or(Error::DimensionMismatch)? = new_bounds;
        self.cache
            .reset_row(row, &new_entries, &self.active_cols, &self.var_bounds)?;
        *self.by_row.get_mut(row).ok_or(Error::DimensionMismatch)? = row_vec;
        self.mark_row_dirty(row);
        Ok(())
    }

    pub(in crate::presolve) fn finalize_empty_rows(&mut self) -> Result<PresolveTerminal, Error> {
        let mut unbounded: Option<(LpCol, i64)> = None;
        let mut active_cols = Vec::with_capacity(self.active_col_count);
        for idx in 0..self.orig_var_count {
            let col = LpCol::new(crate::types::checked_u32(
                idx,
                milp_core::index::TableKind::IndexTable,
            )?);
            if !self.active_cols.contains(col) {
                continue;
            }
            active_cols.push(col);
            let c = self.min_obj(col)?.get();
            let iv = self.var_bounds(col)?;
            if c > 0 && iv.lower().is_unbounded() {
                unbounded = Some((col, -1));
            } else if c < 0 && iv.upper().is_unbounded() {
                unbounded = Some((col, 1));
            }
        }
        if let Some((ucol, dir)) = unbounded {
            let mut base = IndexVec::try_constant(self.orig_var_count, 0_i64)?;
            for col in active_cols {
                let iv = self.var_bounds(col)?;
                *base.get_mut(col).ok_or(Error::DimensionMismatch)? = iv
                    .lower()
                    .as_finite()
                    .or_else(|| iv.upper().as_finite())
                    .map_or(0_i64, |v| v.get());
            }
            return Ok(PresolveTerminal::Unbounded {
                base,
                col: ucol,
                dir,
            });
        }
        for col in active_cols {
            let c = self.min_obj(col)?.get();
            let iv = self.var_bounds(col)?;
            let val = match c.cmp(&0) {
                std::cmp::Ordering::Greater => iv.lower().as_finite(),
                std::cmp::Ordering::Less => iv.upper().as_finite(),
                std::cmp::Ordering::Equal => {
                    iv.lower().as_finite().or_else(|| iv.upper().as_finite())
                }
            }
            .copied()
            .unwrap_or(Coeff::ZERO);
            if !self.try_fix_col(col, val)? {
                return Err(Error::ExactOverflow);
            }
        }
        Ok(PresolveTerminal::Solved)
    }

    pub(in crate::presolve) fn into_postsolve_for_terminal(self) -> Result<Postsolve, Error> {
        Ok(Postsolve::new(
            BasisMap::empty(self.orig_var_count, self.orig_row_count)?,
            self.ops,
        ))
    }
}
