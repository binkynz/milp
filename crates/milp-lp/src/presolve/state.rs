//! Mutable presolve workspace backed by [`PeerMatrix<LpRow, LpCol, Coeff>`] (O(1) swap-remove
//! without manual cross-links), dirty worklists, bounds, costs, and the reversible [`RecoveryOp`]
//! log.

use std::cmp::Ordering;

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::{LpCol, LpRow, OrigCol, OrigRow, PresolvedCol, PresolvedRow, SpaceMap};
use milp_core::domain::{BoundSide, Coeff, Endpoint, Interval, ObjSense, Sign};
use milp_core::index::{BitSet, CapacityError, IndexVec, Key, TableKind, Worklist};
use milp_core::sparse::PeerMatrix;
use milp_core::util::usize_to_u64;
use milp_exact::wide::Wide;

use super::PresolveTerminal;
use super::activity::{RowActivity, RowBoundsCache, TermOp, term_pair};
use super::basis_map::BasisMap;
use super::ops::{FixColOp, RecoveryOp};
use super::postsolve::{Postsolve, PrimalPostsolve};
use crate::error::Error;
use crate::lp::Model;

/// Mutable presolve state owning active masks, bounds, minimization-oriented costs, a
/// [`PeerMatrix`] incidence store, dirty worklists, incremental [`RowBoundsCache`], and the
/// reversible [`RecoveryOp`] log.
#[derive(Clone, Debug)]
pub(crate) struct PresolveState {
    sense: ObjSense,
    active_rows: BitSet<LpRow>,
    active_cols: BitSet<LpCol>,
    active_row_count: usize,
    active_col_count: usize,
    min_obj: IndexVec<LpCol, Coeff>,
    obj_offset: Wide,
    var_bounds: IndexVec<LpCol, Interval<Coeff>>,
    row_bounds: IndexVec<LpRow, Interval<Coeff>>,
    matrix: PeerMatrix<LpRow, LpCol, Coeff>,
    dirty_rows: Worklist<LpRow>,
    cache: RowBoundsCache,
    ops: Vec<RecoveryOp>,
    doubleton_cursor: usize,
    dominance_cursor: usize,
    implied_free_cursor: usize,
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
        let (mut min_obj, mut var_bounds) = (
            IndexVec::with_capacity(var_count),
            IndexVec::with_capacity(var_count),
        );
        let mut col_counts = vec![0_usize; var_count];
        for col in model.all_var_bounds().keys() {
            let _ = active_cols.insert(col);
            let obj = model.obj_coeff(col).ok_or(Error::DimensionMismatch)?;
            let _ = min_obj.push(Self::orient_cost(model.sense(), obj))?;
            let _ = var_bounds.push(model.var_bounds(col).ok_or(Error::DimensionMismatch)?)?;
        }
        let (mut row_bounds, mut row_counts) =
            (IndexVec::with_capacity(row_count), vec![0_usize; row_count]);
        let mut dirty_rows = Worklist::new(row_u32);
        for row in model.all_row_bounds().keys() {
            let _ = active_rows.insert(row);
            dirty_rows.push(row);
            let _ = row_bounds.push(model.row_bounds(row).ok_or(Error::DimensionMismatch)?)?;
            let (cols, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
            let mut deg = 0_usize;
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                if !coeff.is_zero() {
                    let s = col_counts
                        .get_mut(col.index())
                        .ok_or(Error::DimensionMismatch)?;
                    *s = s.saturating_add(1);
                    deg = deg.saturating_add(1);
                }
            }
            *row_counts
                .get_mut(row.index())
                .ok_or(Error::DimensionMismatch)? = deg;
        }

        let mut matrix = PeerMatrix::new();
        matrix.reset_with_counts(&row_counts, &col_counts)?;
        let mut cache = RowBoundsCache::new(row_count)?;
        for row in model.all_row_bounds().keys() {
            let (cols, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                if coeff.is_zero() {
                    continue;
                }
                matrix.insert_within_cap(row, col, coeff)?;
                let bounds = *var_bounds.get(col).ok_or(Error::DimensionMismatch)?;
                let (lo, hi) = term_pair(coeff, bounds);
                cache.apply_term(row, lo, hi, TermOp::Add)?;
            }
        }
        Ok(Self {
            sense: model.sense(),
            active_rows,
            active_cols,
            active_row_count: row_count,
            active_col_count: var_count,
            min_obj,
            obj_offset: Wide::from_i64(model.min_obj_offset().get()),
            var_bounds,
            row_bounds,
            matrix,
            dirty_rows,
            cache,
            ops: Vec::new(),
            doubleton_cursor: 0,
            dominance_cursor: 0,
            implied_free_cursor: 0,
        })
    }

    pub(super) fn orient_cost(sense: ObjSense, coeff: Coeff) -> Coeff {
        match sense {
            ObjSense::Minimize => coeff,
            ObjSense::Maximize => -coeff,
        }
    }

    pub(super) fn orig_var_count(&self) -> usize {
        self.var_bounds.len()
    }
    pub(super) fn orig_row_count(&self) -> usize {
        self.row_bounds.len()
    }
    pub(super) const fn active_row_count(&self) -> usize {
        self.active_row_count
    }
    pub(super) const fn active_col_count(&self) -> usize {
        self.active_col_count
    }
    pub(super) const fn active_nnz(&self) -> usize {
        self.matrix.nnz()
    }
    pub(super) fn is_row_active(&self, row: LpRow) -> bool {
        self.active_rows.contains(row)
    }
    pub(super) fn is_col_active(&self, col: LpCol) -> bool {
        self.active_cols.contains(col)
    }
    pub(super) fn row_degree(&self, row: LpRow) -> Result<usize, Error> {
        (row.index() < self.row_bounds.len())
            .then(|| self.matrix.row_len(row))
            .ok_or(Error::DimensionMismatch)
    }
    pub(super) fn col_degree(&self, col: LpCol) -> Result<usize, Error> {
        (col.index() < self.var_bounds.len())
            .then(|| self.matrix.col_len(col))
            .ok_or(Error::DimensionMismatch)
    }
    pub(super) const fn doubleton_cursor(&self) -> usize {
        self.doubleton_cursor
    }
    pub(super) const fn dominance_cursor(&self) -> usize {
        self.dominance_cursor
    }
    pub(super) const fn implied_free_cursor(&self) -> usize {
        self.implied_free_cursor
    }
    pub(super) const fn set_doubleton_cursor(&mut self, c: usize) {
        self.doubleton_cursor = c;
    }
    pub(super) const fn set_dominance_cursor(&mut self, c: usize) {
        self.dominance_cursor = c;
    }
    pub(super) const fn set_implied_free_cursor(&mut self, c: usize) {
        self.implied_free_cursor = c;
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
        let (cols, coeffs) = self
            .matrix
            .row_entries(row)
            .ok_or(Error::DimensionMismatch)?;
        out.extend(cols.iter().copied().zip(coeffs.iter().copied()));
        Ok(())
    }

    pub(super) fn fill_col_entries(
        &self,
        col: LpCol,
        out: &mut Vec<(LpRow, Coeff)>,
    ) -> Result<(), Error> {
        out.clear();
        let (rows, coeffs) = self
            .matrix
            .col_entries(col)
            .ok_or(Error::DimensionMismatch)?;
        out.extend(rows.iter().copied().zip(coeffs.iter().copied()));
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
            let (rows, coeffs) = self
                .matrix
                .col_entries(col)
                .ok_or(Error::DimensionMismatch)?;
            let row_count = self.row_bounds.len();
            if rows.iter().any(|r| r.index() >= row_count) {
                return Err(Error::DimensionMismatch);
            }
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                let (old_lo, old_hi) = term_pair(coeff, old);
                let (new_lo, new_hi) = term_pair(coeff, next);
                self.cache.apply_term(row, old_lo, old_hi, TermOp::Sub)?;
                self.cache.apply_term(row, new_lo, new_hi, TermOp::Add)?;
                if self.active_rows.contains(row) {
                    self.dirty_rows.push(row);
                }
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
        let (lo, hi) = match side {
            BoundSide::Lower => {
                if matches!(*old.lower(), Endpoint::Finite(cur) if bound <= cur) {
                    return Some((old, false));
                }
                (Endpoint::Finite(bound), *old.upper())
            }
            BoundSide::Upper => {
                if matches!(*old.upper(), Endpoint::Finite(cur) if bound >= cur) {
                    return Some((old, false));
                }
                (*old.lower(), Endpoint::Finite(bound))
            }
        };
        Some((Interval::new(lo, hi).ok()?, true))
    }

    pub(crate) fn deactivate_row(&mut self, row: LpRow) -> Result<(), Error> {
        if row.index() >= self.row_bounds.len() {
            return Err(Error::DimensionMismatch);
        }
        if !self.active_rows.remove(row) {
            return Ok(());
        }
        self.active_row_count = self.active_row_count.saturating_sub(1);
        while self.matrix.pop_row_entry(row)?.is_some() {}
        self.matrix.compact_if_fragmented()?;
        Ok(())
    }

    pub(crate) fn deactivate_col(&mut self, col: LpCol) -> Result<(), Error> {
        let bounds = self.var_bounds(col)?;
        if !self.active_cols.remove(col) {
            return Ok(());
        }
        self.active_col_count = self.active_col_count.saturating_sub(1);
        while let Some((row, coeff)) = self.matrix.pop_col_entry(col)? {
            let (lo, hi) = term_pair(coeff, bounds);
            self.cache.apply_term(row, lo, hi, TermOp::Sub)?;
            self.mark_row_dirty(row);
        }
        self.matrix.compact_if_fragmented()?;
        Ok(())
    }

    pub(crate) fn can_shift_row(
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

    pub(crate) fn try_fix_col(&mut self, col: LpCol, value: Coeff) -> Result<bool, Error> {
        self.try_fix_col_inner(col, value, true)
    }

    fn try_fix_col_inner(
        &mut self,
        col: LpCol,
        value: Coeff,
        update_offset: bool,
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
        if update_offset {
            let obj_shift =
                Wide::from_i128(i128::from(min_obj_val.get()) * i128::from(value.get()));
            if !self.add_obj_offset(obj_shift) {
                return Ok(false);
            }
        }
        for (row, shifted) in new_bounds {
            self.set_row_bounds(row, shifted)?;
        }
        self.deactivate_col(col)?;
        *self
            .var_bounds
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = Interval::point(value);
        self.ops.push(RecoveryOp::FixCol(FixColOp {
            col,
            value,
            min_obj: min_obj_val,
            col_entries: entries,
        }));
        Ok(true)
    }

    pub(crate) fn replace_row(
        &mut self,
        row: LpRow,
        new_bounds: Interval<Coeff>,
        mut new_entries: Vec<(LpCol, Coeff)>,
    ) -> Result<(), Error> {
        if row.index() >= self.row_bounds.len() {
            return Err(Error::DimensionMismatch);
        }
        let var_count = self.var_bounds.len();
        new_entries.retain(|&(c, v)| {
            c.index() < var_count && self.active_cols.contains(c) && !v.is_zero()
        });
        new_entries.sort_unstable_by_key(|&(c, _)| c);
        if new_entries
            .windows(2)
            .any(|w| matches!((w.first(), w.get(1)), (Some(&(c1, _)), Some(&(c2, _))) if c1 == c2))
        {
            return Err(Error::DimensionMismatch);
        }
        let old_len = self.matrix.row_len(row);
        let projected_nnz = self
            .matrix
            .nnz()
            .saturating_sub(old_len)
            .checked_add(new_entries.len())
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Nonzeros, usize::MAX))?;
        let _ = TableKind::Nonzeros.check_u32(projected_nnz)?;

        self.matrix.compact_if_fragmented()?;
        while self.matrix.pop_row_entry(row)?.is_some() {}
        for &(col, coeff) in &new_entries {
            let _ = self.matrix.insert(row, col, coeff)?;
        }
        *self
            .row_bounds
            .get_mut(row)
            .ok_or(Error::DimensionMismatch)? = new_bounds;
        self.cache
            .reset_row(row, &new_entries, &self.active_cols, &self.var_bounds)?;
        self.mark_row_dirty(row);
        Ok(())
    }

    pub(crate) fn finalize_empty_rows(&mut self) -> Result<PresolveTerminal, Error> {
        let orig_vars = self.orig_var_count();
        let mut unbounded: Option<(LpCol, Sign)> = None;
        let mut active_cols = Vec::with_capacity(self.active_col_count);
        for idx in 0..orig_vars {
            let col = LpCol::new(TableKind::IndexTable.check_u32(idx)?);
            if !self.active_cols.contains(col) {
                continue;
            }
            active_cols.push(col);
            let c = self.min_obj(col)?.get();
            let iv = self.var_bounds(col)?;
            if c > 0 && iv.lower().is_unbounded() {
                unbounded = Some((col, Sign::Neg));
            } else if c < 0 && iv.upper().is_unbounded() {
                unbounded = Some((col, Sign::Pos));
            }
        }
        if let Some((col, dir)) = unbounded {
            let mut base = IndexVec::try_constant(orig_vars, Coeff::ZERO)?;
            for c in active_cols {
                let iv = self.var_bounds(c)?;
                let v = iv.lower().as_finite().or_else(|| iv.upper().as_finite());
                *base.get_mut(c).ok_or(Error::DimensionMismatch)? =
                    v.copied().unwrap_or(Coeff::ZERO);
            }
            return Ok(PresolveTerminal::Unbounded { base, col, dir });
        }
        // Terminal `Solved` discards `obj_offset` and replays exact `Value`/`Rational` ops.
        for col in active_cols {
            let iv = self.var_bounds(col)?;
            let val = match self.min_obj(col)?.get().cmp(&0) {
                Ordering::Greater => iv.lower().as_finite(),
                Ordering::Less => iv.upper().as_finite(),
                Ordering::Equal => iv.lower().as_finite().or_else(|| iv.upper().as_finite()),
            }
            .copied()
            .unwrap_or(Coeff::ZERO);
            if !self.try_fix_col_inner(col, val, false)? {
                return Err(Error::ExactOverflow);
            }
        }
        Ok(PresolveTerminal::Solved)
    }

    pub(crate) fn into_postsolve_for_terminal(self) -> Result<PrimalPostsolve, Error> {
        Ok(PrimalPostsolve::new(
            BasisMap::empty(self.orig_var_count(), self.orig_row_count())?,
            self.ops,
        ))
    }

    pub(crate) fn into_reduced_model(
        self,
        control: &mut RunControl<'_>,
    ) -> Result<(Model, Postsolve), Error> {
        let (orig_vars, orig_rows) = (self.orig_var_count(), self.orig_row_count());
        let ops = usize_to_u64(
            self.active_col_count
                .saturating_add(self.active_row_count)
                .saturating_add(self.matrix.nnz()),
        )
        .max(1);
        control.charge_ops_or_stop(CounterFamily::Scan, Ops::new(ops))?;

        let mut orig_to_red_col: IndexVec<OrigCol, Option<PresolvedCol>> =
            IndexVec::try_constant(orig_vars, None)?;
        let mut red_to_orig_col: IndexVec<PresolvedCol, OrigCol> =
            IndexVec::with_capacity(self.active_col_count);
        let mut builder = Model::builder().with_sense(self.sense);
        let offset = Coeff::from_wide(self.obj_offset).ok_or(Error::ExactOverflow)?;
        builder.set_obj_offset_coeff(Self::orient_cost(self.sense, offset));
        for idx in 0..orig_vars {
            let raw = TableKind::Columns.check_u32(idx)?;
            let orig = LpCol::new(raw);
            if !self.active_cols.contains(orig) {
                continue;
            }
            let bounds = self.var_bounds(orig)?;
            let min_c = self.min_obj(orig)?;
            let red = builder.add_var_coeff(bounds, Self::orient_cost(self.sense, min_c))?;
            *orig_to_red_col
                .get_mut(OrigCol::from_index(raw))
                .ok_or(Error::DimensionMismatch)? = Some(PresolvedCol::from_index(red.get()));
            let _ = red_to_orig_col.push(OrigCol::from_index(raw))?;
        }
        let mut orig_to_red_row: IndexVec<OrigRow, Option<PresolvedRow>> =
            IndexVec::try_constant(orig_rows, None)?;
        let mut red_to_orig_row: IndexVec<PresolvedRow, OrigRow> =
            IndexVec::with_capacity(self.active_row_count);
        let mut entries = Vec::new();
        for idx in 0..orig_rows {
            let raw = TableKind::Rows.check_u32(idx)?;
            let orig = LpRow::new(raw);
            if !self.active_rows.contains(orig) {
                continue;
            }
            let bounds = self.row_bounds(orig)?;
            let (cols, coeffs) = self
                .matrix
                .row_entries(orig)
                .ok_or(Error::DimensionMismatch)?;
            entries.clear();
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                let red_c = orig_to_red_col
                    .get(OrigCol::from_index(col.get()))
                    .copied()
                    .flatten()
                    .ok_or(Error::DimensionMismatch)?;
                entries.push((LpCol::from_index(red_c.get()), coeff));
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
            SpaceMap::from_entries(orig_to_red_col),
            red_to_orig_col,
            SpaceMap::from_entries(orig_to_red_row),
            red_to_orig_row,
        )?;
        Ok((
            model,
            Postsolve::Primal(PrimalPostsolve::new(map, self.ops)),
        ))
    }
}
