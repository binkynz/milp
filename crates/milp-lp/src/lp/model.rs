//! Strictly immutable exact [`Coeff`] LP [`Model`] and validating [`ModelBuilder`].
//!
//! All finite coefficients, offsets, and bounds are validated into [`Coeff`] at builder
//! boundaries so negation and magnitude extraction are always overflow-free.

#[cfg(feature = "bigint")]
use milp_core::coord::ObjectiveId;
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, Endpoint, Interval, ObjSense};
use milp_core::index::{CapacityError, IndexVec, TableKind};
#[cfg(feature = "bigint")]
use milp_core::problem::Problem;
use milp_core::sparse::{Lines, Matrix};

#[cfg(feature = "bigint")]
use crate::error::BoundError;
use crate::error::{BoundError as LpBoundError, Error, ModelError};

/// Strictly immutable exact [`Coeff`] LP model backed by synchronized CSC/CSR [`Matrix`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    sense: ObjSense,
    obj_offset: Coeff,
    obj: IndexVec<LpCol, Coeff>,
    var_bounds: IndexVec<LpCol, Interval<Coeff>>,
    row_bounds: IndexVec<LpRow, Interval<Coeff>>,
    matrix: Matrix<LpRow, LpCol, Coeff>,
}

impl Model {
    /// Returns a fresh empty [`ModelBuilder`] defaulting to [`ObjSense::Minimize`].
    #[must_use]
    pub fn builder() -> ModelBuilder {
        ModelBuilder::new()
    }

    /// Converts a validated [`milp_core::problem::Problem`] and objective `obj` into a [`Model`].
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::InvalidModel`], or any builder error.
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    pub fn try_from_problem(problem: &Problem, obj: ObjectiveId) -> Result<Self, Error> {
        use std::collections::BTreeMap;

        use milp_exact::wide::Wide;

        let objective = problem
            .objectives()
            .get(obj.index())
            .ok_or(Error::DimensionMismatch)?;
        if !objective.offset.is_integer() {
            return Err(Error::InvalidModel(ModelError::NonIntegerObjOffset));
        }
        let offset = Wide::from_bigint(&objective.offset.numerator())
            .and_then(Wide::to_i64)
            .ok_or(Error::InvalidModel(ModelError::ObjOffsetOutOfRange))?;
        let mut builder = ModelBuilder::new().with_sense(objective.sense);
        builder.set_obj_offset(offset)?;
        let mut costs = BTreeMap::new();
        for &(col, coeff) in &objective.terms {
            let _ = Self::parse_coeff(coeff)?;
            if costs.insert(col, coeff).is_some() {
                return Err(Error::InvalidModel(ModelError::DuplicateObjEntry));
            }
        }
        let mut col_map = BTreeMap::new();
        for (orig_col, column) in problem.cols().iter() {
            let lp_col = builder.add_var(column.bounds, costs.remove(&orig_col).unwrap_or(0))?;
            let _ = col_map.insert(orig_col, lp_col);
        }
        if !costs.is_empty() {
            return Err(Error::DimensionMismatch);
        }
        for (_, row) in problem.rows().iter() {
            let (lo, hi) = row.kind.sides();
            let bounds =
                Interval::new(lo, hi).map_err(|_| Error::InvalidBound(BoundError::Inverted))?;
            let entries: Vec<_> = row
                .terms
                .iter()
                .map(|&(oc, c)| {
                    col_map
                        .get(&oc)
                        .map(|&lc| (lc, c))
                        .ok_or(Error::DimensionMismatch)
                })
                .collect::<Result<_, _>>()?;
            let _ = builder.add_row_with_entries(bounds, &entries)?;
        }
        builder.build()
    }

    /// Optimization sense.
    #[must_use]
    pub const fn sense(&self) -> ObjSense {
        self.sense
    }
    /// Objective constant offset in the model's original sense.
    #[must_use]
    pub const fn obj_offset(&self) -> Coeff {
        self.obj_offset
    }
    /// Objective constant offset oriented for minimization.
    #[must_use]
    pub fn min_obj_offset(&self) -> Coeff {
        match self.sense {
            ObjSense::Minimize => self.obj_offset,
            ObjSense::Maximize => -self.obj_offset,
        }
    }
    /// Number of structural variables.
    #[must_use]
    pub fn var_count(&self) -> usize {
        self.var_bounds.len()
    }
    /// Number of constraint rows.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.row_bounds.len()
    }
    /// Total extended column count (`var_count + row_count`).
    #[must_use]
    pub fn col_count(&self) -> usize {
        self.var_bounds.len().saturating_add(self.row_bounds.len())
    }
    /// Total number of stored nonzero entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.matrix.nnz()
    }
    /// Objective coefficient for structural variable `col`.
    #[must_use]
    pub fn obj_coeff(&self, col: LpCol) -> Option<Coeff> {
        self.obj.get(col).copied()
    }
    /// Objective coefficient vector.
    #[must_use]
    pub const fn obj(&self) -> &IndexVec<LpCol, Coeff> {
        &self.obj
    }
    /// Domain interval for structural variable `col`.
    #[must_use]
    pub fn var_bounds(&self, col: LpCol) -> Option<Interval<Coeff>> {
        self.var_bounds.get(col).copied()
    }
    /// Activity interval for constraint row `row`.
    #[must_use]
    pub fn row_bounds(&self, row: LpRow) -> Option<Interval<Coeff>> {
        self.row_bounds.get(row).copied()
    }
    /// All structural variable bound intervals.
    #[must_use]
    pub const fn all_var_bounds(&self) -> &IndexVec<LpCol, Interval<Coeff>> {
        &self.var_bounds
    }
    /// All constraint row bound intervals.
    #[must_use]
    pub const fn all_row_bounds(&self) -> &IndexVec<LpRow, Interval<Coeff>> {
        &self.row_bounds
    }
    /// `(rows, coeffs)` slices for column `col`.
    #[must_use]
    pub fn col(&self, col: LpCol) -> Option<(&[LpRow], &[Coeff])> {
        self.matrix.col(col)
    }
    /// `(cols, coeffs)` slices for row `row`.
    #[must_use]
    pub fn row(&self, row: LpRow) -> Option<(&[LpCol], &[Coeff])> {
        self.matrix.row(row)
    }
    /// Column-major compressed sparse storage.
    #[must_use]
    pub const fn by_col(&self) -> &Lines<LpRow, Coeff> {
        self.matrix.by_col()
    }
    /// Row-major compressed sparse storage.
    #[must_use]
    pub const fn by_row(&self) -> &Lines<LpCol, Coeff> {
        self.matrix.by_row()
    }

    /// Validates `value != i64::MIN`, mapping failures to [`Error::InvalidModel`].
    pub(super) fn parse_coeff(value: i64) -> Result<Coeff, Error> {
        Coeff::new(value).map_err(|_| Error::InvalidModel(ModelError::MinIntCoeff))
    }

    /// Validates a finite `Endpoint<i64>` does not equal `i64::MIN`, mapping failures to
    /// [`Error::InvalidBound`].
    pub(super) fn parse_endpoint(endpoint: Endpoint<i64>) -> Result<Endpoint<Coeff>, Error> {
        Coeff::from_endpoint(endpoint)
            .map_err(|_| Error::InvalidBound(LpBoundError::MinIntEndpoint))
    }

    /// Validates an `Interval<i64>` has no `i64::MIN` endpoint, mapping failures to
    /// [`Error::InvalidBound`].
    pub(super) fn parse_interval(interval: Interval<i64>) -> Result<Interval<Coeff>, Error> {
        Coeff::from_interval(interval)
            .map_err(|_| Error::InvalidBound(LpBoundError::MinIntEndpoint))
    }

    /// Validates, sorts by column, rejects duplicates (including zero-coeff duplicates), and drops zeros.
    pub(super) fn normalize_coeff_row_entries(
        var_count: usize,
        entries: &[(LpCol, Coeff)],
    ) -> Result<Vec<(LpCol, Coeff)>, Error> {
        let mut sorted = Vec::with_capacity(entries.len());
        for &(col, coeff) in entries {
            if col.index() >= var_count {
                return Err(Error::DimensionMismatch);
            }
            sorted.push((col, coeff));
        }
        sorted.sort_unstable_by_key(|&(col, _)| col);
        if sorted
            .windows(2)
            .any(|p| p.first().map(|e| e.0) == p.get(1).map(|e| e.0))
        {
            return Err(Error::InvalidModel(ModelError::DuplicateRowEntry));
        }
        sorted.retain(|&(_, coeff)| !coeff.is_zero());
        Ok(sorted)
    }

    /// Validates, sorts by column, rejects duplicates (including zero-coeff duplicates), and drops zeros.
    pub(super) fn normalize_row_entries(
        var_count: usize,
        entries: &[(LpCol, i64)],
    ) -> Result<Vec<(LpCol, Coeff)>, Error> {
        let mut converted = Vec::with_capacity(entries.len());
        for &(col, coeff) in entries {
            converted.push((col, Self::parse_coeff(coeff)?));
        }
        Self::normalize_coeff_row_entries(var_count, &converted)
    }
}

/// Bundled variable specification preventing partial mutation between bounds and objective arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VarSpec {
    bounds: Interval<Coeff>,
    obj: Coeff,
}

/// Incremental validating builder producing an immutable [`Model`].
#[derive(Clone, Debug)]
pub struct ModelBuilder {
    sense: ObjSense,
    obj_offset: Coeff,
    vars: IndexVec<LpCol, VarSpec>,
    row_bounds: IndexVec<LpRow, Interval<Coeff>>,
    entries: Vec<(LpRow, LpCol, Coeff)>,
}

impl Default for ModelBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelBuilder {
    /// Creates an empty builder minimizing zero.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sense: ObjSense::Minimize,
            obj_offset: Coeff::ZERO,
            vars: IndexVec::new(),
            row_bounds: IndexVec::new(),
            entries: Vec::new(),
        }
    }
    /// Sets the optimization sense and returns `self`.
    #[must_use]
    pub const fn with_sense(mut self, sense: ObjSense) -> Self {
        self.sense = sense;
        self
    }
    /// Sets the constant objective offset.
    /// # Errors
    /// Returns [`Error::InvalidModel`] when `offset` is rejected by [`Coeff::new`].
    pub fn set_obj_offset(&mut self, offset: i64) -> Result<(), Error> {
        self.set_obj_offset_coeff(Model::parse_coeff(offset)?);
        Ok(())
    }
    /// Sets the validated constant objective offset directly without `i64` round-trip.
    pub(crate) const fn set_obj_offset_coeff(&mut self, offset: Coeff) {
        self.obj_offset = offset;
    }
    /// Number of variables added so far.
    #[must_use]
    pub fn var_count(&self) -> usize {
        self.vars.len()
    }
    /// Number of rows added so far.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.row_bounds.len()
    }

    /// Adds a structural variable with validated `bounds` and objective coefficient `obj`.
    /// # Errors
    /// Returns [`Error::InvalidBound`], [`Error::InvalidModel`], or [`Error::Capacity`].
    pub fn add_var(&mut self, bounds: Interval<i64>, obj: i64) -> Result<LpCol, Error> {
        self.add_var_coeff(Model::parse_interval(bounds)?, Model::parse_coeff(obj)?)
    }

    /// Adds a structural variable using pre-validated [`Coeff`] bounds and objective.
    pub(crate) fn add_var_coeff(
        &mut self,
        bounds: Interval<Coeff>,
        obj: Coeff,
    ) -> Result<LpCol, Error> {
        Ok(self.vars.push(VarSpec { bounds, obj })?)
    }

    /// Adds a constraint row with validated activity `bounds`.
    /// # Errors
    /// Returns [`Error::InvalidBound`] or [`Error::Capacity`].
    pub fn add_row(&mut self, bounds: Interval<i64>) -> Result<LpRow, Error> {
        self.add_row_coeff(Model::parse_interval(bounds)?)
    }

    /// Adds a constraint row using pre-validated [`Coeff`] bounds.
    pub(crate) fn add_row_coeff(&mut self, bounds: Interval<Coeff>) -> Result<LpRow, Error> {
        Ok(self.row_bounds.push(bounds)?)
    }

    /// Appends a sparse matrix entry `(row, col, coeff)`. Duplicate `(row, col)` pairs—including
    /// exact zeros—are rejected during [`Self::build`] consistently with
    /// [`Self::add_row_with_entries`].
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] on invalid indices or [`Error::InvalidModel`] if
    /// `coeff` is rejected by [`Coeff::new`].
    pub fn add_entry(&mut self, row: LpRow, col: LpCol, coeff: i64) -> Result<(), Error> {
        if row.index() >= self.row_bounds.len() || col.index() >= self.vars.len() {
            return Err(Error::DimensionMismatch);
        }
        let coeff = Model::parse_coeff(coeff)?;
        self.entries.push((row, col, coeff));
        Ok(())
    }

    /// Atomically adds a constraint row together with its `(col, coeff)` entries.
    /// # Errors
    /// Returns [`Error::InvalidBound`], [`Error::InvalidModel`], [`Error::DimensionMismatch`], or
    /// [`Error::Capacity`] without mutating the builder on failure.
    pub fn add_row_with_entries(
        &mut self,
        bounds: Interval<i64>,
        entries: &[(LpCol, i64)],
    ) -> Result<LpRow, Error> {
        let bounds = Model::parse_interval(bounds)?;
        let norm = Model::normalize_row_entries(self.vars.len(), entries)?;
        let row = self.row_bounds.push(bounds)?;
        for (col, coeff) in norm {
            self.entries.push((row, col, coeff));
        }
        Ok(row)
    }

    /// Atomically adds a constraint row using pre-validated [`Coeff`] bounds and entries.
    pub(crate) fn add_row_entries_coeff(
        &mut self,
        bounds: Interval<Coeff>,
        entries: &[(LpCol, Coeff)],
    ) -> Result<LpRow, Error> {
        let norm = Model::normalize_coeff_row_entries(self.vars.len(), entries)?;
        let row = self.row_bounds.push(bounds)?;
        for (col, coeff) in norm {
            self.entries.push((row, col, coeff));
        }
        Ok(row)
    }

    /// Finalizes and validates the immutable [`Model`].
    /// # Errors
    /// Returns [`Error::Capacity`], [`Error::InvalidModel`], or [`Error::Sparse`].
    pub fn build(self) -> Result<Model, Error> {
        let (var_count, row_count) = (self.vars.len(), self.row_bounds.len());
        let total = var_count
            .checked_add(row_count)
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Columns, usize::MAX))?;
        let _ = u32::try_from(total)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Columns, total))?;
        let row_u32 = u32::try_from(row_count)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, row_count))?;

        let mut buckets: Vec<Vec<(LpRow, Coeff)>> = vec![Vec::new(); var_count];
        for (row, col, coeff) in self.entries {
            buckets
                .get_mut(col.index())
                .ok_or(Error::DimensionMismatch)?
                .push((row, coeff));
        }
        let mut by_col =
            Lines::with_capacity(row_u32, var_count, buckets.iter().map(Vec::len).sum());
        for mut bucket in buckets {
            bucket.sort_unstable_by_key(|&(row, _)| row);
            if bucket
                .windows(2)
                .any(|p| p.first().map(|e| e.0) == p.get(1).map(|e| e.0))
            {
                return Err(Error::InvalidModel(ModelError::DuplicateMatrixEntry));
            }
            bucket.retain(|&(_, coeff)| !coeff.is_zero());
            let _ = by_col.push_line(bucket)?;
        }
        let matrix = Matrix::from_columns(by_col)?;
        let mut obj = IndexVec::with_capacity(var_count);
        let mut var_bounds = IndexVec::with_capacity(var_count);
        for (_, spec) in self.vars.iter() {
            let _ = var_bounds.push(spec.bounds)?;
            let _ = obj.push(spec.obj)?;
        }
        Ok(Model {
            sense: self.sense,
            obj_offset: self.obj_offset,
            obj,
            var_bounds,
            row_bounds: self.row_bounds,
            matrix,
        })
    }
}
