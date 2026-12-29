//! Original-to-reduced [`BasisMap`] with deterministic basis crush and uncrush projections.

use milp_core::domain::{Interval, ObjSense};
use milp_core::index::{BitSet, IndexVec};
use milp_exact::wide::Wide;

use super::activity::wide_to_coeff;
use super::ops::RecoveryOp;
use super::postsolve::Postsolve;
use super::state::orient_cost;
use crate::basis::{BasisSnapshot, Partition, Status};
use crate::lp::Model;
use crate::types::{
    Coeff, ColumnKind, Error, LpCol, LpRow, classify_col, logical_col, structural_col,
};

/// Bijection between surviving reduced variables/rows and the original model space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BasisMap {
    pub(super) orig_var_count: usize,
    pub(super) orig_row_count: usize,
    pub(super) orig_to_red_col: IndexVec<LpCol, Option<LpCol>>,
    pub(super) red_to_orig_col: IndexVec<LpCol, LpCol>,
    pub(super) orig_to_red_row: IndexVec<LpRow, Option<LpRow>>,
    pub(super) red_to_orig_row: IndexVec<LpRow, LpRow>,
}

impl BasisMap {
    /// Creates an explicit basis map from computed index tables, validating dimensions.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] when index table lengths disagree with counts.
    pub fn new(
        orig_var_count: usize,
        orig_row_count: usize,
        orig_to_red_col: IndexVec<LpCol, Option<LpCol>>,
        red_to_orig_col: IndexVec<LpCol, LpCol>,
        orig_to_red_row: IndexVec<LpRow, Option<LpRow>>,
        red_to_orig_row: IndexVec<LpRow, LpRow>,
    ) -> Result<Self, Error> {
        if orig_to_red_col.len() != orig_var_count
            || orig_to_red_row.len() != orig_row_count
            || red_to_orig_col.len() > orig_var_count
            || red_to_orig_row.len() > orig_row_count
        {
            return Err(Error::DimensionMismatch);
        }
        Ok(Self {
            orig_var_count,
            orig_row_count,
            orig_to_red_col,
            red_to_orig_col,
            orig_to_red_row,
            red_to_orig_row,
        })
    }

    /// Creates an empty map for terminal solves where no reduced rows/columns remain.
    /// # Errors
    /// Returns [`Error::Capacity`] when counts overflow index capacity.
    pub fn empty(orig_var_count: usize, orig_row_count: usize) -> Result<Self, Error> {
        Ok(Self {
            orig_var_count,
            orig_row_count,
            orig_to_red_col: IndexVec::try_constant(orig_var_count, None)?,
            red_to_orig_col: IndexVec::new(),
            orig_to_red_row: IndexVec::try_constant(orig_row_count, None)?,
            red_to_orig_row: IndexVec::new(),
        })
    }

    /// Original structural variable count.
    #[must_use]
    pub const fn orig_var_count(&self) -> usize {
        self.orig_var_count
    }
    /// Original constraint row count.
    #[must_use]
    pub const fn orig_row_count(&self) -> usize {
        self.orig_row_count
    }
    /// Reduced structural variable count.
    #[must_use]
    pub fn red_var_count(&self) -> usize {
        self.red_to_orig_col.len()
    }
    /// Reduced constraint row count.
    #[must_use]
    pub fn red_row_count(&self) -> usize {
        self.red_to_orig_row.len()
    }
    /// Maps a reduced structural column back to its original index.
    #[must_use]
    pub fn orig_col(&self, red: LpCol) -> Option<LpCol> {
        self.red_to_orig_col.get(red).copied()
    }
    /// Maps a reduced constraint row back to its original index.
    #[must_use]
    pub fn orig_row(&self, red: LpRow) -> Option<LpRow> {
        self.red_to_orig_row.get(red).copied()
    }
    /// Maps an original structural column to its reduced index when retained.
    #[must_use]
    pub fn red_col(&self, orig: LpCol) -> Option<LpCol> {
        self.orig_to_red_col.get(orig).copied().flatten()
    }
    /// Maps an original constraint row to its reduced index when retained.
    #[must_use]
    pub fn red_row(&self, orig: LpRow) -> Option<LpRow> {
        self.orig_to_red_row.get(orig).copied().flatten()
    }

    /// Projects an original basis snapshot onto the reduced model while guaranteeing a valid
    /// full-rank partition bijection.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::Capacity`] on invalid dimensions.
    pub fn crush_basis(
        &self,
        orig_snap: &BasisSnapshot,
        red_model: &Model,
    ) -> Result<BasisSnapshot, Error> {
        if orig_snap.row_count() != self.orig_row_count
            || orig_snap.col_status().len() != self.orig_var_count + self.orig_row_count
            || red_model.var_count() != self.red_var_count()
            || red_model.row_count() != self.red_row_count()
        {
            return Err(Error::DimensionMismatch);
        }
        let mut part = Partition::logical_with_bounds(
            red_model.all_var_bounds().iter().map(|(_, &iv)| iv),
            red_model.var_count(),
            red_model.row_count(),
        )?;
        let mut vacated = Vec::new();
        for (red_c, &orig_c) in self.red_to_orig_col.iter() {
            if let Some(&st) = orig_snap.col_status().get(structural_col(orig_c))
                && st.is_nonbasic()
            {
                let target_iv = red_model
                    .var_bounds(red_c)
                    .ok_or(Error::DimensionMismatch)?;
                part.set_nonbasic_status(structural_col(red_c), sanitize_nonbasic(st, target_iv))?;
            }
        }
        for (red_r, &orig_r) in self.red_to_orig_row.iter() {
            let orig_l = logical_col(self.orig_var_count, orig_r)?;
            if let Some(&st) = orig_snap.col_status().get(orig_l)
                && st.is_nonbasic()
                && let Some(pos) = part.position_of(logical_col(red_model.var_count(), red_r)?)
            {
                let target_iv = red_model
                    .row_bounds(red_r)
                    .ok_or(Error::DimensionMismatch)?;
                vacated.push((pos, sanitize_nonbasic(st, target_iv)));
            }
        }
        let mut slots = vacated.into_iter();
        for (red_c, &orig_c) in self.red_to_orig_col.iter() {
            if let Some(&st) = orig_snap.col_status().get(structural_col(orig_c))
                && st.is_basic()
                && let Some((pos, leaving_st)) = slots.next()
            {
                let _ = part.swap(pos, structural_col(red_c), leaving_st)?;
            }
        }
        Ok(part.snapshot())
    }

    /// Lifts a reduced basis snapshot back to the original model while guaranteeing a valid
    /// partition bijection (dropped rows receive basic logicals).
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::Capacity`] on invalid dimensions.
    pub fn uncrush_basis(
        &self,
        red_snap: &BasisSnapshot,
        orig_model: &Model,
    ) -> Result<BasisSnapshot, Error> {
        let red_vars = self.red_var_count();
        let red_rows = self.red_row_count();
        if red_snap.row_count() != red_rows
            || red_snap.col_status().len() != red_vars + red_rows
            || orig_model.var_count() != self.orig_var_count
            || orig_model.row_count() != self.orig_row_count
        {
            return Err(Error::DimensionMismatch);
        }
        let mut part = Partition::logical_with_bounds(
            orig_model.all_var_bounds().iter().map(|(_, &iv)| iv),
            self.orig_var_count,
            self.orig_row_count,
        )?;
        let mut vacated = Vec::new();
        for (red_c, &orig_c) in self.red_to_orig_col.iter() {
            if let Some(&st) = red_snap.col_status().get(structural_col(red_c))
                && st.is_nonbasic()
            {
                let target_iv = orig_model
                    .var_bounds(orig_c)
                    .ok_or(Error::DimensionMismatch)?;
                part.set_nonbasic_status(structural_col(orig_c), sanitize_nonbasic(st, target_iv))?;
            }
        }
        for (red_r, &orig_r) in self.red_to_orig_row.iter() {
            let red_l = logical_col(red_vars, red_r)?;
            if let Some(&st) = red_snap.col_status().get(red_l)
                && st.is_nonbasic()
                && let Some(pos) = part.position_of(logical_col(self.orig_var_count, orig_r)?)
            {
                let target_iv = orig_model
                    .row_bounds(orig_r)
                    .ok_or(Error::DimensionMismatch)?;
                vacated.push((pos, sanitize_nonbasic(st, target_iv)));
            }
        }
        let mut slots = vacated.into_iter();
        for (_, &red_col) in red_snap.basic_cols().iter() {
            if let Some(ColumnKind::Structural(red_c)) = classify_col(red_vars, red_rows, red_col)
                && let Some(&orig_c) = self.red_to_orig_col.get(red_c)
                && let Some((pos, leaving_st)) = slots.next()
            {
                let _ = part.swap(pos, structural_col(orig_c), leaving_st)?;
            }
        }
        Ok(part.snapshot())
    }
}

/// Owned snapshot of active presolve arrays consumed to build the compacted [`Model`].
pub(super) struct CompactParts {
    pub(super) sense: ObjSense,
    pub(super) orig_var_count: usize,
    pub(super) orig_row_count: usize,
    pub(super) active_cols: BitSet<LpCol>,
    pub(super) active_rows: BitSet<LpRow>,
    pub(super) active_col_count: usize,
    pub(super) active_row_count: usize,
    pub(super) min_obj: IndexVec<LpCol, Coeff>,
    pub(super) obj_offset: Wide,
    pub(super) var_bounds: IndexVec<LpCol, Interval<Coeff>>,
    pub(super) row_bounds: IndexVec<LpRow, Interval<Coeff>>,
    pub(super) by_row: IndexVec<LpRow, Vec<(LpCol, Coeff)>>,
    pub(super) ops: Vec<RecoveryOp>,
}

impl CompactParts {
    pub(super) fn build(self) -> Result<(Model, Postsolve), Error> {
        let mut orig_to_red_col = IndexVec::try_constant(self.orig_var_count, None)?;
        let mut red_to_orig_col = IndexVec::with_capacity(self.active_col_count);
        let mut builder = Model::builder().with_sense(self.sense);
        let offset = wide_to_coeff(self.obj_offset).ok_or(Error::ExactOverflow)?;
        builder.set_obj_offset(orient_cost(self.sense, offset).get())?;
        for idx in 0..self.orig_var_count {
            let orig = LpCol::new(u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?);
            if !self.active_cols.contains(orig) {
                continue;
            }
            let iv = self.var_bounds.get(orig).ok_or(Error::DimensionMismatch)?;
            let bounds = Interval::new(iv.lower().map(Coeff::get), iv.upper().map(Coeff::get))
                .map_err(|_| Error::InvalidBound("inverted bound"))?;
            let min_c = *self.min_obj.get(orig).ok_or(Error::DimensionMismatch)?;
            let red = builder.add_var(bounds, orient_cost(self.sense, min_c).get())?;
            *orig_to_red_col
                .get_mut(orig)
                .ok_or(Error::DimensionMismatch)? = Some(red);
            let _ = red_to_orig_col.push(orig)?;
        }
        let mut orig_to_red_row = IndexVec::try_constant(self.orig_row_count, None)?;
        let mut red_to_orig_row = IndexVec::with_capacity(self.active_row_count);
        for idx in 0..self.orig_row_count {
            let orig = LpRow::new(u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?);
            if !self.active_rows.contains(orig) {
                continue;
            }
            let iv = self.row_bounds.get(orig).ok_or(Error::DimensionMismatch)?;
            let bounds = Interval::new(iv.lower().map(Coeff::get), iv.upper().map(Coeff::get))
                .map_err(|_| Error::InvalidBound("inverted row bound"))?;
            let row_raw = self.by_row.get(orig).ok_or(Error::DimensionMismatch)?;
            let mut entries = Vec::with_capacity(row_raw.len());
            for &(orig_c, coeff) in row_raw {
                if !self.active_cols.contains(orig_c) || coeff.is_zero() {
                    continue;
                }
                let red_c = orig_to_red_col
                    .get(orig_c)
                    .copied()
                    .flatten()
                    .ok_or(Error::DimensionMismatch)?;
                entries.push((red_c, coeff.get()));
            }
            let red = builder.add_row_with_entries(bounds, &entries)?;
            *orig_to_red_row
                .get_mut(orig)
                .ok_or(Error::DimensionMismatch)? = Some(red);
            let _ = red_to_orig_row.push(orig)?;
        }
        let model = builder.build()?;
        let map = BasisMap::new(
            self.orig_var_count,
            self.orig_row_count,
            orig_to_red_col,
            red_to_orig_col,
            orig_to_red_row,
            red_to_orig_row,
        )?;
        Ok((model, Postsolve::new(map, self.ops)))
    }
}

fn sanitize_nonbasic(status: Status, bounds: Interval<Coeff>) -> Status {
    match status {
        Status::AtLower if bounds.lower().is_finite() => Status::AtLower,
        Status::AtUpper if bounds.upper().is_finite() => Status::AtUpper,
        Status::Fixed if bounds.lower().is_finite() && bounds.lower() == bounds.upper() => {
            Status::Fixed
        }
        Status::Free if bounds.lower().is_unbounded() && bounds.upper().is_unbounded() => {
            Status::Free
        }
        Status::Basic(_)
        | Status::AtLower
        | Status::AtUpper
        | Status::Fixed
        | Status::Free
        | Status::SuperBasic => Status::default_nonbasic(bounds),
    }
}
