//! Strictly immutable exact [`Coeff`] LP [`Model`] and validating [`ModelBuilder`].
//!
//! All finite coefficients, offsets, and bounds are validated into [`Coeff`] at builder
//! boundaries so negation and magnitude extraction are always overflow-free.

#[cfg(feature = "bigint")]
use milp_core::coord::ObjectiveId;
use milp_core::domain::{Interval, ObjSense};
use milp_core::index::{CapacityError, IndexVec, TableKind};
#[cfg(feature = "bigint")]
use milp_core::problem::Problem;
use milp_core::sparse::Lines;

#[cfg(feature = "bigint")]
use crate::engine::types::BoundError;
use crate::engine::types::{Coeff, Error, LpCol, LpRow, ModelError, parse_coeff, parse_interval};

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
        converted.push((col, parse_coeff(coeff)?));
    }
    normalize_coeff_row_entries(var_count, &converted)
}

/// Strictly immutable exact [`Coeff`] LP model backed by synchronized CSC and CSR [`Lines`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    sense: ObjSense,
    obj_offset: Coeff,
    obj: IndexVec<LpCol, Coeff>,
    var_bounds: IndexVec<LpCol, Interval<Coeff>>,
    row_bounds: IndexVec<LpRow, Interval<Coeff>>,
    by_col: Lines<LpRow, Coeff>,
    by_row: Lines<LpCol, Coeff>,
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
            let _ = parse_coeff(coeff)?;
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
        self.by_col.nnz()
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
        self.by_col.line(col.get())
    }
    /// `(cols, coeffs)` slices for row `row`.
    #[must_use]
    pub fn row(&self, row: LpRow) -> Option<(&[LpCol], &[Coeff])> {
        self.by_row.line(row.get())
    }
    /// Column-major compressed sparse storage.
    #[must_use]
    pub const fn by_col(&self) -> &Lines<LpRow, Coeff> {
        &self.by_col
    }
    /// Row-major compressed sparse storage.
    #[must_use]
    pub const fn by_row(&self) -> &Lines<LpCol, Coeff> {
        &self.by_row
    }
}

/// Incremental validating builder producing an immutable [`Model`].
#[derive(Clone, Debug)]
pub struct ModelBuilder {
    sense: ObjSense,
    obj_offset: Coeff,
    obj: IndexVec<LpCol, Coeff>,
    var_bounds: IndexVec<LpCol, Interval<Coeff>>,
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
            obj: IndexVec::new(),
            var_bounds: IndexVec::new(),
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
        self.set_obj_offset_coeff(parse_coeff(offset)?);
        Ok(())
    }
    /// Sets the validated constant objective offset directly without `i64` round-trip.
    pub(crate) const fn set_obj_offset_coeff(&mut self, offset: Coeff) {
        self.obj_offset = offset;
    }
    /// Number of variables added so far.
    #[must_use]
    pub fn var_count(&self) -> usize {
        self.var_bounds.len()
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
        self.add_var_coeff(parse_interval(bounds)?, parse_coeff(obj)?)
    }

    /// Adds a structural variable using pre-validated [`Coeff`] bounds and objective.
    pub(crate) fn add_var_coeff(
        &mut self,
        bounds: Interval<Coeff>,
        obj: Coeff,
    ) -> Result<LpCol, Error> {
        let col = self.var_bounds.push(bounds)?;
        if col != self.obj.push(obj)? {
            return Err(Error::DimensionMismatch);
        }
        Ok(col)
    }

    /// Adds a constraint row with validated activity `bounds`.
    /// # Errors
    /// Returns [`Error::InvalidBound`] or [`Error::Capacity`].
    pub fn add_row(&mut self, bounds: Interval<i64>) -> Result<LpRow, Error> {
        self.add_row_coeff(parse_interval(bounds)?)
    }

    /// Adds a constraint row using pre-validated [`Coeff`] bounds.
    pub(crate) fn add_row_coeff(&mut self, bounds: Interval<Coeff>) -> Result<LpRow, Error> {
        Ok(self.row_bounds.push(bounds)?)
    }

    /// Appends a sparse matrix entry `(row, col, coeff)`, ignoring exact zeros.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] on invalid indices or [`Error::InvalidModel`] if
    /// `coeff` is rejected by [`Coeff::new`].
    pub fn add_entry(&mut self, row: LpRow, col: LpCol, coeff: i64) -> Result<(), Error> {
        if row.index() >= self.row_bounds.len() || col.index() >= self.var_bounds.len() {
            return Err(Error::DimensionMismatch);
        }
        let coeff = parse_coeff(coeff)?;
        if !coeff.is_zero() {
            self.entries.push((row, col, coeff));
        }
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
        let bounds = parse_interval(bounds)?;
        let norm = normalize_row_entries(self.var_bounds.len(), entries)?;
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
        let norm = normalize_coeff_row_entries(self.var_bounds.len(), entries)?;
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
        let (var_count, row_count) = (self.var_bounds.len(), self.row_bounds.len());
        let total = var_count
            .checked_add(row_count)
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Columns, usize::MAX))?;
        let _ = u32::try_from(total)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Columns, total))?;
        let row_u32 = u32::try_from(row_count)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, row_count))?;

        let mut buckets: Vec<Vec<(LpRow, Coeff)>> = vec![Vec::new(); var_count];
        for (row, col, coeff) in self.entries {
            if !coeff.is_zero() {
                buckets
                    .get_mut(col.index())
                    .ok_or(Error::DimensionMismatch)?
                    .push((row, coeff));
            }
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
            let _ = by_col.push_line(bucket)?;
        }
        let by_row = by_col.transpose::<LpCol>()?;
        Ok(Model {
            sense: self.sense,
            obj_offset: self.obj_offset,
            obj: self.obj,
            var_bounds: self.var_bounds,
            row_bounds: self.row_bounds,
            by_col,
            by_row,
        })
    }
}
