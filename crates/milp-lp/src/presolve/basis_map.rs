//! Original-to-reduced [`BasisMap`] typed with [`SpaceMap`] coordinates and unified
//! [`BasisProjector`] crush/uncrush projections.

use milp_core::coord::{LpCol, LpRow, OrigCol, OrigRow, PresolvedCol, PresolvedRow, SpaceMap};
use milp_core::index::{IndexVec, Key};

use crate::basis::{BasisProjector, BasisSnapshot};
use crate::error::Error;
use crate::lp::{Col, ColumnKind, Model};

/// Bijection between surviving reduced variables/rows and the original model space,
/// storing typed [`SpaceMap`] forward tables so original and reduced spaces cannot mix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BasisMap {
    orig_to_red_col: SpaceMap<OrigCol, PresolvedCol>,
    red_to_orig_col: IndexVec<PresolvedCol, OrigCol>,
    orig_to_red_row: SpaceMap<OrigRow, PresolvedRow>,
    red_to_orig_row: IndexVec<PresolvedRow, OrigRow>,
}

impl BasisMap {
    /// Creates an explicit basis map from typed mapping tables, validating the full bijection.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] when tables fail bijection invariants.
    pub(crate) fn new(
        orig_to_red_col: SpaceMap<OrigCol, PresolvedCol>,
        red_to_orig_col: IndexVec<PresolvedCol, OrigCol>,
        orig_to_red_row: SpaceMap<OrigRow, PresolvedRow>,
        red_to_orig_row: IndexVec<PresolvedRow, OrigRow>,
    ) -> Result<Self, Error> {
        Self::validate_bijection(&orig_to_red_col, &red_to_orig_col)?;
        Self::validate_bijection(&orig_to_red_row, &red_to_orig_row)?;
        Ok(Self {
            orig_to_red_col,
            red_to_orig_col,
            orig_to_red_row,
            red_to_orig_row,
        })
    }

    fn validate_bijection<O: Key, R: Key>(
        orig_to_red: &SpaceMap<O, R>,
        red_to_orig: &IndexVec<R, O>,
    ) -> Result<(), Error> {
        if red_to_orig.len() > orig_to_red.len() {
            return Err(Error::DimensionMismatch);
        }
        for (red, &orig) in red_to_orig.iter() {
            if orig_to_red.get(orig) != Some(red) {
                return Err(Error::DimensionMismatch);
            }
        }
        for (orig, red_opt) in orig_to_red.iter() {
            if let Some(red) = red_opt
                && red_to_orig.get(red) != Some(&orig)
            {
                return Err(Error::DimensionMismatch);
            }
        }
        Ok(())
    }

    /// Creates an empty map for terminal solves where no reduced rows/columns remain.
    /// # Errors
    /// Returns [`Error::Capacity`] when counts overflow index capacity.
    pub(crate) fn empty(orig_var_count: usize, orig_row_count: usize) -> Result<Self, Error> {
        Ok(Self {
            orig_to_red_col: SpaceMap::from_entries(IndexVec::try_constant(orig_var_count, None)?),
            red_to_orig_col: IndexVec::new(),
            orig_to_red_row: SpaceMap::from_entries(IndexVec::try_constant(orig_row_count, None)?),
            red_to_orig_row: IndexVec::new(),
        })
    }

    /// Original structural variable count.
    #[must_use]
    pub(crate) fn orig_var_count(&self) -> usize {
        self.orig_to_red_col.len()
    }
    /// Original constraint row count.
    #[must_use]
    pub(crate) fn orig_row_count(&self) -> usize {
        self.orig_to_red_row.len()
    }
    /// Reduced structural variable count.
    #[must_use]
    pub(crate) fn red_var_count(&self) -> usize {
        self.red_to_orig_col.len()
    }
    /// Reduced constraint row count.
    #[must_use]
    pub(crate) fn red_row_count(&self) -> usize {
        self.red_to_orig_row.len()
    }
    /// Maps a reduced structural column back to its original index.
    #[must_use]
    pub(crate) fn orig_col(&self, red: LpCol) -> Option<LpCol> {
        self.red_to_orig_col
            .get(PresolvedCol::from_index(red.get()))
            .map(|c| LpCol::from_index(c.get()))
    }
    /// Maps a reduced constraint row back to its original index.
    #[must_use]
    pub(crate) fn orig_row(&self, red: LpRow) -> Option<LpRow> {
        self.red_to_orig_row
            .get(PresolvedRow::from_index(red.get()))
            .map(|r| LpRow::from_index(r.get()))
    }
    /// Maps an original structural column to its reduced index when retained.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn red_col(&self, orig: LpCol) -> Option<LpCol> {
        self.orig_to_red_col
            .get(OrigCol::from_index(orig.get()))
            .map(|c| LpCol::from_index(c.get()))
    }

    /// Projects an original basis snapshot onto the reduced model while guaranteeing a valid
    /// full-rank partition bijection.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::Capacity`] on invalid dimensions.
    #[cfg(test)]
    pub(crate) fn crush_basis(
        &self,
        orig_snap: &BasisSnapshot,
        red_model: &Model,
    ) -> Result<BasisSnapshot, Error> {
        if orig_snap.row_count() != self.orig_row_count()
            || orig_snap.col_status().len() != self.orig_var_count() + self.orig_row_count()
            || red_model.var_count() != self.red_var_count()
            || red_model.row_count() != self.red_row_count()
        {
            return Err(Error::DimensionMismatch);
        }
        let mut proj = BasisProjector::new(
            red_model.all_var_bounds().iter().map(|(_, &iv)| iv),
            red_model.var_count(),
            red_model.row_count(),
            orig_snap,
        )?;
        for (red_p, &orig_o) in self.red_to_orig_col.iter() {
            let red_c = LpCol::from_index(red_p.get());
            let orig_c = LpCol::from_index(orig_o.get());
            let target_iv = red_model
                .var_bounds(red_c)
                .ok_or(Error::DimensionMismatch)?;
            proj.copy_nonbasic_var(orig_c, red_c, target_iv)?;
        }
        for (red_p, &orig_o) in self.red_to_orig_row.iter() {
            let red_r = LpRow::from_index(red_p.get());
            let orig_r = LpRow::from_index(orig_o.get());
            let target_iv = red_model
                .row_bounds(red_r)
                .ok_or(Error::DimensionMismatch)?;
            proj.record_vacated_row(
                Col::logical(self.orig_var_count(), orig_r)?,
                red_r,
                target_iv,
            )?;
        }
        let basic_targets = self.red_to_orig_col.iter().filter_map(|(red_p, &orig_o)| {
            let orig_c = LpCol::from_index(orig_o.get());
            let st = orig_snap.col_status().get(Col::structural(orig_c))?;
            st.is_basic().then_some(LpCol::from_index(red_p.get()))
        });
        Ok(proj.finish(basic_targets)?.snapshot())
    }

    /// Lifts a reduced basis snapshot back to the original model while guaranteeing a valid
    /// partition bijection (dropped rows receive basic logicals).
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::Capacity`] on invalid dimensions.
    pub(crate) fn uncrush_basis(
        &self,
        red_snap: &BasisSnapshot,
        orig_model: &Model,
    ) -> Result<BasisSnapshot, Error> {
        let orig_vars = self.orig_var_count();
        let orig_rows = self.orig_row_count();
        let red_vars = self.red_var_count();
        let red_rows = self.red_row_count();
        if red_snap.row_count() != red_rows
            || red_snap.col_status().len() != red_vars + red_rows
            || orig_model.var_count() != orig_vars
            || orig_model.row_count() != orig_rows
        {
            return Err(Error::DimensionMismatch);
        }
        let mut proj = BasisProjector::new(
            orig_model.all_var_bounds().iter().map(|(_, &iv)| iv),
            orig_vars,
            orig_rows,
            red_snap,
        )?;
        for (red_p, &orig_o) in self.red_to_orig_col.iter() {
            let red_c = LpCol::from_index(red_p.get());
            let orig_c = LpCol::from_index(orig_o.get());
            let target_iv = orig_model
                .var_bounds(orig_c)
                .ok_or(Error::DimensionMismatch)?;
            proj.copy_nonbasic_var(red_c, orig_c, target_iv)?;
        }
        for (red_p, &orig_o) in self.red_to_orig_row.iter() {
            let red_r = LpRow::from_index(red_p.get());
            let orig_r = LpRow::from_index(orig_o.get());
            let target_iv = orig_model
                .row_bounds(orig_r)
                .ok_or(Error::DimensionMismatch)?;
            proj.record_vacated_row(Col::logical(red_vars, red_r)?, orig_r, target_iv)?;
        }
        let basic_targets = red_snap.basic_cols().iter().filter_map(|(_, &red_col)| {
            let Some(ColumnKind::Structural(red_c)) = red_col.classify(red_vars, red_rows) else {
                return None;
            };
            self.red_to_orig_col
                .get(PresolvedCol::from_index(red_c.get()))
                .map(|&orig_o| LpCol::from_index(orig_o.get()))
        });
        Ok(proj.finish(basic_targets)?.snapshot())
    }
}
