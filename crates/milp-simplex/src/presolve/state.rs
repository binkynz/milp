//! Mutable presolve workspace with soft-deleted CSC/CSR incidence lists, bounds, costs, and
//! the reversible [`RecoveryOp`] log.

use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense};
use milp_core::index::{BitSet, IndexVec};
use milp_exact::wide::Wide;

use super::PresolveTerminal;
use super::activity::{RowActivity, RowBoundsCache, term_pair, wide_to_coeff};
use super::basis_map::BasisMap;
use super::ops::RecoveryOp;
use super::postsolve::Postsolve;
use crate::lp::Model;
use crate::types::{Coeff, Error, LpCol, LpRow};

/// Mutable presolve state owning active masks, bounds, minimization-oriented costs, dynamic
/// CSC/CSR incidence lists, incremental `RowBoundsCache`, and the reversible [`RecoveryOp`] log.
#[derive(Clone, Debug)]
pub struct PresolveState {
    sense: ObjSense,
    orig_var_count: usize,
    orig_row_count: usize,
    active_rows: BitSet<LpRow>,
    active_cols: BitSet<LpCol>,
    active_row_count: usize,
    active_col_count: usize,
    row_deg: IndexVec<LpRow, u32>,
    col_deg: IndexVec<LpCol, u32>,
    min_obj: IndexVec<LpCol, Coeff>,
    obj_offset: Wide,
    var_bounds: IndexVec<LpCol, Interval<Coeff>>,
    row_bounds: IndexVec<LpRow, Interval<Coeff>>,
    by_row: IndexVec<LpRow, Vec<(LpCol, Coeff)>>,
    by_col: IndexVec<LpCol, Vec<(LpRow, Coeff)>>,
    cache: RowBoundsCache,
    ops: Vec<RecoveryOp>,
}

impl PresolveState {
    /// Initializes a fresh presolve state directly from immutable `model`.
    /// # Errors
    /// Returns [`Error::Capacity`] or [`Error::DimensionMismatch`] on invalid model sizes.
    pub fn from_model(model: &Model) -> Result<Self, Error> {
        let (var_count, row_count) = (model.var_count(), model.row_count());
        let var_u32 = u32::try_from(var_count).map_err(|_| Error::DimensionMismatch)?;
        let row_u32 = u32::try_from(row_count).map_err(|_| Error::DimensionMismatch)?;
        let mut active_cols = BitSet::new(var_u32);
        let mut active_rows = BitSet::new(row_u32);
        let mut min_obj = IndexVec::with_capacity(var_count);
        let mut var_bounds = IndexVec::with_capacity(var_count);
        let mut by_col = IndexVec::with_capacity(var_count);
        let mut col_deg = IndexVec::with_capacity(var_count);
        for col in model.all_var_bounds().keys() {
            let _ = active_cols.insert(col);
            let obj = model.obj_coeff(col).ok_or(Error::DimensionMismatch)?;
            let _ = min_obj.push(orient_cost(model.sense(), obj))?;
            let _ = var_bounds.push(model.var_bounds(col).ok_or(Error::DimensionMismatch)?)?;
            let (rows, coeffs) = model.col(col).ok_or(Error::DimensionMismatch)?;
            let entries: Vec<_> = rows.iter().zip(coeffs).map(|(&r, &c)| (r, c)).collect();
            let _ = col_deg
                .push(u32::try_from(entries.len()).map_err(|_| Error::DimensionMismatch)?)?;
            let _ = by_col.push(entries)?;
        }
        let mut row_bounds = IndexVec::with_capacity(row_count);
        let mut by_row = IndexVec::with_capacity(row_count);
        let mut row_deg = IndexVec::with_capacity(row_count);
        let mut cache = RowBoundsCache::new(row_count, row_u32)?;
        for row in model.all_row_bounds().keys() {
            let _ = active_rows.insert(row);
            let _ = row_bounds.push(model.row_bounds(row).ok_or(Error::DimensionMismatch)?)?;
            let (cols, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
            let entries: Vec<_> = cols.iter().zip(coeffs).map(|(&c, &v)| (c, v)).collect();
            let _ = row_deg
                .push(u32::try_from(entries.len()).map_err(|_| Error::DimensionMismatch)?)?;
            cache.reset_row(row, &entries, &active_cols, &var_bounds)?;
            let _ = by_row.push(entries)?;
        }
        Ok(Self {
            sense: model.sense(),
            orig_var_count: var_count,
            orig_row_count: row_count,
            active_rows,
            active_cols,
            active_row_count: row_count,
            active_col_count: var_count,
            row_deg,
            col_deg,
            min_obj,
            obj_offset: Wide::from_i64(model.min_obj_offset().get()),
            var_bounds,
            row_bounds,
            by_row,
            by_col,
            cache,
            ops: Vec::new(),
        })
    }

    pub(super) const fn orig_var_count(&self) -> usize {
        self.orig_var_count
    }
    pub(super) const fn orig_row_count(&self) -> usize {
        self.orig_row_count
    }
    pub(super) const fn active_row_count(&self) -> usize {
        self.active_row_count
    }
    pub(super) fn is_row_active(&self, row: LpRow) -> bool {
        self.active_rows.contains(row)
    }
    pub(super) fn is_col_active(&self, col: LpCol) -> bool {
        self.active_cols.contains(col)
    }
    pub(super) fn row_degree(&self, row: LpRow) -> Result<usize, Error> {
        self.row_deg
            .get(row)
            .map(|&d| milp_core::util::u32_to_usize(d))
            .ok_or(Error::DimensionMismatch)
    }
    pub(super) fn col_degree(&self, col: LpCol) -> Result<usize, Error> {
        self.col_deg
            .get(col)
            .map(|&d| milp_core::util::u32_to_usize(d))
            .ok_or(Error::DimensionMismatch)
    }
    pub(super) fn var_bounds(&self, col: LpCol) -> Result<Interval<Coeff>, Error> {
        self.var_bounds
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)
    }
    pub(super) fn row_bounds(&self, row: LpRow) -> Result<Interval<Coeff>, Error> {
        self.row_bounds
            .get(row)
            .copied()
            .ok_or(Error::DimensionMismatch)
    }
    pub(super) fn min_obj(&self, col: LpCol) -> Result<Coeff, Error> {
        self.min_obj
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)
    }
    pub(super) fn activity(&self, row: LpRow) -> Option<RowActivity> {
        self.cache.activity(row)
    }
    pub(super) fn activity_excluding(
        &self,
        row: LpRow,
        coeff: Coeff,
        bounds: Interval<Coeff>,
    ) -> Option<RowActivity> {
        self.cache.activity_excluding(row, coeff, bounds)
    }
    pub(super) fn record_op(&mut self, op: RecoveryOp) {
        self.ops.push(op);
    }
    pub(super) fn set_min_obj(&mut self, col: LpCol, next: Coeff) -> Result<(), Error> {
        *self.min_obj.get_mut(col).ok_or(Error::DimensionMismatch)? = next;
        Ok(())
    }
    pub(super) fn add_obj_offset(&mut self, delta: Wide) -> bool {
        match self
            .obj_offset
            .checked_add(&delta)
            .filter(|&next| wide_to_coeff(next).is_some())
        {
            Some(next) => {
                self.obj_offset = next;
                true
            }
            None => false,
        }
    }

    pub(super) fn active_row_entries(&self, row: LpRow) -> Result<Vec<(LpCol, Coeff)>, Error> {
        Ok(self
            .by_row
            .get(row)
            .ok_or(Error::DimensionMismatch)?
            .iter()
            .copied()
            .filter(|&(c, v)| self.active_cols.contains(c) && !v.is_zero())
            .collect())
    }

    pub(super) fn active_col_entries(&self, col: LpCol) -> Result<Vec<(LpRow, Coeff)>, Error> {
        Ok(self
            .by_col
            .get(col)
            .ok_or(Error::DimensionMismatch)?
            .iter()
            .copied()
            .filter(|&(r, v)| self.active_rows.contains(r) && !v.is_zero())
            .collect())
    }

    pub(super) fn set_var_bounds(
        &mut self,
        col: LpCol,
        next: Interval<Coeff>,
    ) -> Result<(), Error> {
        let old = self.var_bounds(col)?;
        if old == next {
            return Ok(());
        }
        if self.active_cols.contains(col) {
            for (row, coeff) in self.active_col_entries(col)? {
                let (old_lo, old_hi) = term_pair(coeff, old);
                let (new_lo, new_hi) = term_pair(coeff, next);
                self.cache.apply_term(row, old_lo, old_hi, false)?;
                self.cache.apply_term(row, new_lo, new_hi, true)?;
            }
        }
        *self
            .var_bounds
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = next;
        Ok(())
    }

    pub(super) fn tighten_interval_side(
        old: Interval<Coeff>,
        side: BoundSide,
        bound: Coeff,
    ) -> Option<(Interval<Coeff>, bool)> {
        match side {
            BoundSide::Lower => {
                if let Endpoint::Finite(cur) = *old.lower()
                    && bound <= cur
                {
                    return Some((old, false));
                }
                Some((
                    Interval::new(Endpoint::Finite(bound), *old.upper()).ok()?,
                    true,
                ))
            }
            BoundSide::Upper => {
                if let Endpoint::Finite(cur) = *old.upper()
                    && bound >= cur
                {
                    return Some((old, false));
                }
                Some((
                    Interval::new(*old.lower(), Endpoint::Finite(bound)).ok()?,
                    true,
                ))
            }
        }
    }

    pub(super) fn deactivate_row(&mut self, row: LpRow) -> Result<(), Error> {
        if !self.active_rows.remove(row) {
            return Ok(());
        }
        self.active_row_count = self.active_row_count.saturating_sub(1);
        let cols: Vec<LpCol> = self
            .by_row
            .get(row)
            .ok_or(Error::DimensionMismatch)?
            .iter()
            .filter(|&&(c, v)| self.active_cols.contains(c) && !v.is_zero())
            .map(|&(c, _)| c)
            .collect();
        for col in cols {
            let deg = self.col_deg.get_mut(col).ok_or(Error::DimensionMismatch)?;
            *deg = deg.saturating_sub(1);
        }
        *self.row_deg.get_mut(row).ok_or(Error::DimensionMismatch)? = 0;
        Ok(())
    }

    pub(super) fn deactivate_col(&mut self, col: LpCol) -> Result<(), Error> {
        if !self.active_cols.remove(col) {
            return Ok(());
        }
        self.active_col_count = self.active_col_count.saturating_sub(1);
        let bounds = self.var_bounds(col)?;
        let rows: Vec<_> = self
            .by_col
            .get(col)
            .ok_or(Error::DimensionMismatch)?
            .iter()
            .copied()
            .filter(|&(r, v)| self.active_rows.contains(r) && !v.is_zero())
            .collect();
        for (row, coeff) in rows {
            let (lo, hi) = term_pair(coeff, bounds);
            self.cache.apply_term(row, lo, hi, false)?;
            let deg = self.row_deg.get_mut(row).ok_or(Error::DimensionMismatch)?;
            *deg = deg.saturating_sub(1);
        }
        *self.col_deg.get_mut(col).ok_or(Error::DimensionMismatch)? = 0;
        Ok(())
    }

    pub(super) fn can_shift_row(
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

    pub(super) fn try_fix_col(&mut self, col: LpCol, value: Coeff) -> Result<bool, Error> {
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
            *self
                .row_bounds
                .get_mut(row)
                .ok_or(Error::DimensionMismatch)? = shifted;
        }
        self.deactivate_col(col)?;
        let fixed = Interval::new(Endpoint::Finite(value), Endpoint::Finite(value))
            .map_err(|_| Error::InvalidBound("fixed interval"))?;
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

    pub(super) fn replace_row(
        &mut self,
        row: LpRow,
        new_bounds: Interval<Coeff>,
        mut new_entries: Vec<(LpCol, Coeff)>,
    ) -> Result<(), Error> {
        new_entries.retain(|&(c, v)| self.active_cols.contains(c) && !v.is_zero());
        new_entries.sort_unstable_by_key(|&(c, _)| c);
        for (col, _) in self.active_row_entries(row)? {
            self.by_col
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)?
                .retain(|&(r, _)| r != row);
            let deg = self.col_deg.get_mut(col).ok_or(Error::DimensionMismatch)?;
            *deg = deg.saturating_sub(1);
        }
        for &(col, coeff) in &new_entries {
            self.by_col
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)?
                .push((row, coeff));
            let deg = self.col_deg.get_mut(col).ok_or(Error::DimensionMismatch)?;
            *deg = deg.saturating_add(1);
        }
        *self.row_deg.get_mut(row).ok_or(Error::DimensionMismatch)? =
            u32::try_from(new_entries.len()).map_err(|_| Error::DimensionMismatch)?;
        *self
            .row_bounds
            .get_mut(row)
            .ok_or(Error::DimensionMismatch)? = new_bounds;
        self.cache
            .reset_row(row, &new_entries, &self.active_cols, &self.var_bounds)?;
        *self.by_row.get_mut(row).ok_or(Error::DimensionMismatch)? = new_entries;
        Ok(())
    }

    pub(super) fn finalize_empty_rows(&mut self) -> Result<PresolveTerminal, Error> {
        let mut unbounded: Option<(LpCol, i64)> = None;
        let mut active_cols = Vec::with_capacity(self.active_col_count);
        for idx in 0..self.orig_var_count {
            let col = LpCol::new(u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?);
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

    pub(super) fn into_postsolve_for_terminal(self) -> Result<Postsolve, Error> {
        Ok(Postsolve::new(
            BasisMap::empty(self.orig_var_count, self.orig_row_count)?,
            self.ops,
        ))
    }

    pub(super) fn into_reduced_model(self) -> Result<(Model, Postsolve), Error> {
        let parts = super::basis_map::CompactParts {
            sense: self.sense,
            orig_var_count: self.orig_var_count,
            orig_row_count: self.orig_row_count,
            active_cols: self.active_cols,
            active_rows: self.active_rows,
            active_col_count: self.active_col_count,
            active_row_count: self.active_row_count,
            min_obj: self.min_obj,
            obj_offset: self.obj_offset,
            var_bounds: self.var_bounds,
            row_bounds: self.row_bounds,
            by_row: self.by_row,
            ops: self.ops,
        };
        parts.build()
    }
}

pub(super) fn orient_cost(sense: ObjSense, coeff: Coeff) -> Coeff {
    match sense {
        ObjSense::Minimize => coeff,
        ObjSense::Maximize => -coeff,
    }
}
