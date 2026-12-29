//! Mutable presolve workspace with back-indexed CSC/CSR incidence lists (O(1) swap-remove),
//! dirty worklists, bounds, costs, and the reversible [`RecoveryOp`] log.

mod mutate;

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::{LpCol, LpRow, OrigCol, OrigRow, PresolvedCol, PresolvedRow, SpaceMap};
use milp_core::domain::{BoundSide, Coeff, Endpoint, Interval, ObjSense};
use milp_core::index::{BitSet, CapacityError, IndexVec, Key, TableKind, Worklist};
use milp_core::util::usize_to_u64;
use milp_exact::wide::Wide;

use super::activity::{RowActivity, RowBoundsCache, term_pair};
use super::basis_map::BasisMap;
use super::ops::RecoveryOp;
use super::postsolve::Postsolve;
use crate::error::Error;
use crate::lp::Model;

#[derive(Clone, Copy, Debug)]
pub(super) struct RowEntry {
    pub(super) col: LpCol,
    pub(super) coeff: Coeff,
    pub(super) col_pos: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ColEntry {
    pub(super) row: LpRow,
    pub(super) coeff: Coeff,
    pub(super) row_pos: u32,
}

/// Mutable presolve state owning active masks, bounds, minimization-oriented costs, O(1)
/// cross-linked CSC/CSR incidence lists, dirty worklists, incremental `RowBoundsCache`, and the
/// reversible [`RecoveryOp`] log.
#[derive(Clone, Debug)]
pub(crate) struct PresolveState {
    pub(super) sense: ObjSense,
    pub(super) orig_var_count: usize,
    pub(super) orig_row_count: usize,
    pub(super) active_rows: BitSet<LpRow>,
    pub(super) active_cols: BitSet<LpCol>,
    pub(super) active_row_count: usize,
    pub(super) active_col_count: usize,
    pub(super) active_nnz: usize,
    pub(super) min_obj: IndexVec<LpCol, Coeff>,
    pub(super) obj_offset: Wide,
    pub(super) var_bounds: IndexVec<LpCol, Interval<Coeff>>,
    pub(super) row_bounds: IndexVec<LpRow, Interval<Coeff>>,
    pub(super) by_row: IndexVec<LpRow, Vec<RowEntry>>,
    pub(super) by_col: IndexVec<LpCol, Vec<ColEntry>>,
    pub(super) dirty_rows: Worklist<LpRow>,
    pub(super) cache: RowBoundsCache,
    pub(super) ops: Vec<RecoveryOp>,
    pub(super) scratch_col: Vec<(LpRow, Coeff)>,
    pub(super) doubleton_cursor: usize,
    pub(super) dominance_cursor: usize,
    pub(super) implied_free_cursor: usize,
}

impl PresolveState {
    /// Initializes a fresh presolve state directly from immutable `model`.
    /// # Errors
    /// Returns [`Error::Capacity`] or [`Error::DimensionMismatch`] on invalid model sizes.
    #[cfg(test)]
    pub(crate) fn from_model(model: &Model) -> Result<Self, Error> {
        Self::from_model_inner(model, None)
    }

    /// Initializes a fresh presolve state from `model`, charging setup scans to `control`.
    pub(super) fn from_model_metered(
        model: &Model,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        Self::from_model_inner(model, Some(control))
    }

    fn from_model_inner(
        model: &Model,
        control: Option<&mut RunControl<'_>>,
    ) -> Result<Self, Error> {
        let (var_count, row_count) = (model.var_count(), model.row_count());
        let var_u32 = TableKind::Columns.check_u32(var_count)?;
        let row_u32 = TableKind::Rows.check_u32(row_count)?;
        if let Some(ctrl) = control {
            let init_ops = usize_to_u64(
                var_count
                    .saturating_add(row_count)
                    .saturating_add(model.nnz()),
            )
            .max(1);
            ctrl.charge_ops_or_stop(CounterFamily::Scan, Ops::new(init_ops))?;
        }
        let mut active_cols = BitSet::new(var_u32);
        let mut active_rows = BitSet::new(row_u32);
        let mut min_obj = IndexVec::with_capacity(var_count);
        let mut var_bounds = IndexVec::with_capacity(var_count);
        let mut by_col: IndexVec<LpCol, Vec<ColEntry>> = IndexVec::with_capacity(var_count);
        for col in model.all_var_bounds().keys() {
            let _ = active_cols.insert(col);
            let obj = model.obj_coeff(col).ok_or(Error::DimensionMismatch)?;
            let _ = min_obj.push(orient_cost(model.sense(), obj))?;
            let _ = var_bounds.push(model.var_bounds(col).ok_or(Error::DimensionMismatch)?)?;
            let _ = by_col.push(Vec::new())?;
        }

        let mut row_bounds = IndexVec::with_capacity(row_count);
        let mut by_row: IndexVec<LpRow, Vec<RowEntry>> = IndexVec::with_capacity(row_count);
        let mut dirty_rows = Worklist::new(row_u32);
        let mut cache = RowBoundsCache::new(row_count, row_u32)?;
        let mut active_nnz = 0_usize;
        for row in model.all_row_bounds().keys() {
            let _ = active_rows.insert(row);
            dirty_rows.push(row);
            let _ = row_bounds.push(model.row_bounds(row).ok_or(Error::DimensionMismatch)?)?;
            let _ = by_row.push(Vec::new())?;
            let (cols, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                if coeff.is_zero() {
                    continue;
                }
                let row_vec = by_row.get_mut(row).ok_or(Error::DimensionMismatch)?;
                let col_vec = by_col.get_mut(col).ok_or(Error::DimensionMismatch)?;
                let row_pos = TableKind::Nonzeros.check_u32(row_vec.len())?;
                let col_pos = TableKind::Nonzeros.check_u32(col_vec.len())?;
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
                let bounds = *var_bounds.get(col).ok_or(Error::DimensionMismatch)?;
                let (lo, hi) = term_pair(coeff, bounds);
                cache.apply_term(row, lo, hi, true)?;
                active_nnz = active_nnz.saturating_add(1);
            }
        }
        Ok(Self {
            sense: model.sense(),
            orig_var_count: var_count,
            orig_row_count: row_count,
            active_rows,
            active_cols,
            active_row_count: row_count,
            active_col_count: var_count,
            active_nnz,
            min_obj,
            obj_offset: Wide::from_i64(model.min_obj_offset().get()),
            var_bounds,
            row_bounds,
            by_row,
            by_col,
            dirty_rows,
            cache,
            ops: Vec::new(),
            scratch_col: Vec::new(),
            doubleton_cursor: 0,
            dominance_cursor: 0,
            implied_free_cursor: 0,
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
    pub(super) const fn active_col_count(&self) -> usize {
        self.active_col_count
    }
    pub(super) const fn active_nnz(&self) -> usize {
        self.active_nnz
    }
    pub(super) fn is_row_active(&self, row: LpRow) -> bool {
        self.active_rows.contains(row)
    }
    pub(super) fn is_col_active(&self, col: LpCol) -> bool {
        self.active_cols.contains(col)
    }
    pub(super) fn row_degree(&self, row: LpRow) -> Result<usize, Error> {
        self.by_row
            .get(row)
            .map(Vec::len)
            .ok_or(Error::DimensionMismatch)
    }
    pub(super) fn col_degree(&self, col: LpCol) -> Result<usize, Error> {
        self.by_col
            .get(col)
            .map(Vec::len)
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
    pub(super) fn mark_row_dirty(&mut self, row: LpRow) {
        if self.active_rows.contains(row) {
            self.dirty_rows.push(row);
        }
    }
    pub(super) fn drain_dirty_rows(&mut self, out: &mut Vec<LpRow>) {
        out.clear();
        while let Some(row) = self.dirty_rows.pop() {
            if self.active_rows.contains(row) {
                out.push(row);
            }
        }
    }
    pub(super) fn set_min_obj(&mut self, col: LpCol, next: Coeff) -> Result<(), Error> {
        *self.min_obj.get_mut(col).ok_or(Error::DimensionMismatch)? = next;
        Ok(())
    }
    pub(super) fn set_row_bounds(
        &mut self,
        row: LpRow,
        next: Interval<Coeff>,
    ) -> Result<(), Error> {
        *self
            .row_bounds
            .get_mut(row)
            .ok_or(Error::DimensionMismatch)? = next;
        self.mark_row_dirty(row);
        Ok(())
    }
    pub(super) fn add_obj_offset(&mut self, delta: Wide) -> bool {
        match self
            .obj_offset
            .checked_add(&delta)
            .filter(|&next| Coeff::from_wide(next).is_some())
        {
            Some(next) => {
                self.obj_offset = next;
                true
            }
            None => false,
        }
    }

    pub(super) fn fill_row_entries(
        &self,
        row: LpRow,
        out: &mut Vec<(LpCol, Coeff)>,
    ) -> Result<(), Error> {
        out.clear();
        let entries = self.by_row.get(row).ok_or(Error::DimensionMismatch)?;
        out.reserve(entries.len());
        for e in entries {
            out.push((e.col, e.coeff));
        }
        Ok(())
    }

    pub(super) fn fill_col_entries(
        &self,
        col: LpCol,
        out: &mut Vec<(LpRow, Coeff)>,
    ) -> Result<(), Error> {
        out.clear();
        let entries = self.by_col.get(col).ok_or(Error::DimensionMismatch)?;
        out.reserve(entries.len());
        for e in entries {
            out.push((e.row, e.coeff));
        }
        Ok(())
    }

    pub(super) fn active_row_entries(&self, row: LpRow) -> Result<Vec<(LpCol, Coeff)>, Error> {
        let mut out = Vec::new();
        self.fill_row_entries(row, &mut out)?;
        Ok(out)
    }

    pub(super) fn active_col_entries(&self, col: LpCol) -> Result<Vec<(LpRow, Coeff)>, Error> {
        let mut out = Vec::new();
        self.fill_col_entries(col, &mut out)?;
        Ok(out)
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
            let mut rows = std::mem::take(&mut self.scratch_col);
            rows.clear();
            if let Some(entries) = self.by_col.get(col) {
                for e in entries {
                    rows.push((e.row, e.coeff));
                }
            }
            for &(row, coeff) in &rows {
                let (old_lo, old_hi) = term_pair(coeff, old);
                let (new_lo, new_hi) = term_pair(coeff, next);
                self.cache.apply_term(row, old_lo, old_hi, false)?;
                self.cache.apply_term(row, new_lo, new_hi, true)?;
                self.mark_row_dirty(row);
            }
            self.scratch_col = rows;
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
}

pub(super) fn orient_cost(sense: ObjSense, coeff: Coeff) -> Coeff {
    match sense {
        ObjSense::Minimize => coeff,
        ObjSense::Maximize => -coeff,
    }
}

impl PresolveState {
    pub(crate) fn into_reduced_model(
        self,
        control: &mut RunControl<'_>,
    ) -> Result<(Model, Postsolve), Error> {
        let ops = usize_to_u64(
            self.active_col_count
                .saturating_add(self.active_row_count)
                .saturating_add(self.active_nnz),
        )
        .max(1);
        control.charge_ops_or_stop(CounterFamily::Scan, Ops::new(ops))?;

        let mut orig_to_red_col: IndexVec<OrigCol, Option<PresolvedCol>> =
            IndexVec::try_constant(self.orig_var_count, None)?;
        let mut red_to_orig_col: IndexVec<PresolvedCol, OrigCol> =
            IndexVec::with_capacity(self.active_col_count);
        let mut builder = Model::builder().with_sense(self.sense);
        let offset = Coeff::from_wide(self.obj_offset).ok_or(Error::ExactOverflow)?;
        builder.set_obj_offset_coeff(orient_cost(self.sense, offset));
        for idx in 0..self.orig_var_count {
            let raw = u32::try_from(idx)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Columns, idx))?;
            let orig = LpCol::new(raw);
            if !self.active_cols.contains(orig) {
                continue;
            }
            let bounds = *self.var_bounds.get(orig).ok_or(Error::DimensionMismatch)?;
            let min_c = *self.min_obj.get(orig).ok_or(Error::DimensionMismatch)?;
            let red = builder.add_var_coeff(bounds, orient_cost(self.sense, min_c))?;
            *orig_to_red_col
                .get_mut(OrigCol::from_index(raw))
                .ok_or(Error::DimensionMismatch)? = Some(PresolvedCol::from_index(red.get()));
            let _ = red_to_orig_col.push(OrigCol::from_index(raw))?;
        }
        let mut orig_to_red_row: IndexVec<OrigRow, Option<PresolvedRow>> =
            IndexVec::try_constant(self.orig_row_count, None)?;
        let mut red_to_orig_row: IndexVec<PresolvedRow, OrigRow> =
            IndexVec::with_capacity(self.active_row_count);
        let mut entries = Vec::new();
        for idx in 0..self.orig_row_count {
            let raw = u32::try_from(idx)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, idx))?;
            let orig = LpRow::new(raw);
            if !self.active_rows.contains(orig) {
                continue;
            }
            let bounds = *self.row_bounds.get(orig).ok_or(Error::DimensionMismatch)?;
            let row_raw = self.by_row.get(orig).ok_or(Error::DimensionMismatch)?;
            entries.clear();
            entries.reserve(row_raw.len());
            for e in row_raw {
                let red_c = orig_to_red_col
                    .get(OrigCol::from_index(e.col.get()))
                    .copied()
                    .flatten()
                    .ok_or(Error::DimensionMismatch)?;
                entries.push((LpCol::from_index(red_c.get()), e.coeff));
            }
            entries.sort_unstable_by_key(|&(c, _)| c);
            let red = builder.add_row_entries_coeff(bounds, &entries)?;
            *orig_to_red_row
                .get_mut(OrigRow::from_index(raw))
                .ok_or(Error::DimensionMismatch)? = Some(PresolvedRow::from_index(red.get()));
            let _ = red_to_orig_row.push(OrigRow::from_index(raw))?;
        }
        let model = builder.build()?;
        let map = BasisMap::new(
            self.orig_var_count,
            self.orig_row_count,
            SpaceMap::from_entries(orig_to_red_col),
            red_to_orig_col,
            SpaceMap::from_entries(orig_to_red_row),
            red_to_orig_row,
        )?;
        Ok((model, Postsolve::new(map, self.ops)))
    }
}
