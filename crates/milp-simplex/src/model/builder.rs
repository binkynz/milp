//! Validated incremental builder for [`super::Model`].

use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::sparse::{Lines, Matrix};

use super::Model;
use crate::error::{Error, TableKind};
use crate::slot::{LpCol, LpRow};

/// Incremental builder constructing a validated immutable [`Model`].
#[derive(Clone, Debug)]
pub struct Builder {
    sense: ObjSense,
    obj_offset: i64,
    obj: IndexVec<LpCol, i64>,
    bounds: IndexVec<LpCol, Interval<i64>>,
    row_bounds: IndexVec<LpRow, Interval<i64>>,
    entries: Vec<(LpRow, LpCol, i64)>,
}

impl Builder {
    /// Creates an empty builder minimizing zero.
    #[must_use]
    pub fn new() -> Builder {
        Builder {
            sense: ObjSense::Minimize,
            obj_offset: 0,
            obj: IndexVec::new(),
            bounds: IndexVec::new(),
            row_bounds: IndexVec::new(),
            entries: Vec::new(),
        }
    }

    /// Sets the optimization sense and returns `self` for chaining.
    #[must_use]
    pub const fn with_sense(mut self, sense: ObjSense) -> Builder {
        self.sense = sense;
        self
    }

    /// Sets the optimization sense.
    pub fn set_sense(&mut self, sense: ObjSense) {
        self.sense = sense;
    }

    /// Sets the constant objective offset.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCoefficient`] when `offset == i64::MIN`.
    pub fn set_obj_offset(&mut self, offset: i64) -> Result<(), Error> {
        Self::validate_coeff(offset)?;
        self.obj_offset = offset;
        Ok(())
    }

    /// Returns the number of variables added so far.
    #[must_use]
    pub fn var_count(&self) -> usize {
        self.bounds.len()
    }

    /// Returns the number of rows added so far.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.row_bounds.len()
    }

    /// Adds a decision variable with validated `bounds` and objective coefficient `obj`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBound`] if a finite endpoint is `i64::MIN`,
    /// [`Error::InvalidCoefficient`] if `obj == i64::MIN`, or
    /// [`Error::CapacityExceeded`] if the variable count exceeds `u32::MAX`.
    pub fn add_var(&mut self, bounds: Interval<i64>, obj: i64) -> Result<LpCol, Error> {
        Self::validate_bound(bounds)?;
        Self::validate_coeff(obj)?;
        let _ = TableKind::ModelVars.checked_len(self.bounds.len())?;
        let col = self.bounds.push(bounds)?;
        let obj_col = self.obj.push(obj)?;
        if col != obj_col {
            return Err(Error::DimensionMismatch);
        }
        Ok(col)
    }

    /// Adds a constraint row with validated activity `bounds`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBound`] if a finite endpoint is `i64::MIN`, or
    /// [`Error::CapacityExceeded`] if the row count exceeds `u32::MAX`.
    pub fn add_row(&mut self, bounds: Interval<i64>) -> Result<LpRow, Error> {
        Self::validate_bound(bounds)?;
        let _ = TableKind::ModelRows.checked_len(self.row_bounds.len())?;
        Ok(self.row_bounds.push(bounds)?)
    }

    /// Appends a matrix entry `(row, col, coeff)`, ignoring exact zeros.
    ///
    /// Duplicate `(row, col)` pairs are rejected during [`Builder::build`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `row` or `col` was not yet added, or
    /// [`Error::InvalidCoefficient`] if `coeff == i64::MIN`.
    pub fn add_entry(&mut self, row: LpRow, col: LpCol, coeff: i64) -> Result<(), Error> {
        if row.index() >= self.row_bounds.len() || col.index() >= self.bounds.len() {
            return Err(Error::DimensionMismatch);
        }
        Self::validate_coeff(coeff)?;
        if coeff != 0 {
            self.entries.push((row, col, coeff));
        }
        Ok(())
    }

    /// Atomically adds a constraint row together with its sparse `(col, coeff)` entries.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBound`], [`Error::InvalidCoefficient`],
    /// [`Error::DimensionMismatch`], [`Error::DuplicateEntry`], or
    /// [`Error::CapacityExceeded`] without mutating the builder on failure.
    pub fn add_row_with_entries(
        &mut self,
        bounds: Interval<i64>,
        entries: &[(LpCol, i64)],
    ) -> Result<LpRow, Error> {
        Self::validate_bound(bounds)?;
        let next_row = TableKind::ModelRows.key_from_usize::<LpRow>(self.row_bounds.len())?;
        let mut seen: Vec<LpCol> = Vec::with_capacity(entries.len());
        for &(col, coeff) in entries {
            if col.index() >= self.bounds.len() {
                return Err(Error::DimensionMismatch);
            }
            Self::validate_coeff(coeff)?;
            if coeff != 0 {
                seen.push(col);
            }
        }
        seen.sort();
        for pair in seen.windows(2) {
            if let [prev, next] = pair
                && prev == next
            {
                return Err(Error::DuplicateEntry);
            }
        }
        let row = self.row_bounds.push(bounds)?;
        debug_assert_eq!(row, next_row);
        for &(col, coeff) in entries {
            if coeff != 0 {
                self.entries.push((row, col, coeff));
            }
        }
        Ok(row)
    }

    /// Atomically adds a decision variable together with its sparse `(row, coeff)` entries.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBound`], [`Error::InvalidCoefficient`],
    /// [`Error::DimensionMismatch`], [`Error::DuplicateEntry`], or
    /// [`Error::CapacityExceeded`] without mutating the builder on failure.
    pub fn add_col_with_entries(
        &mut self,
        bounds: Interval<i64>,
        obj: i64,
        entries: &[(LpRow, i64)],
    ) -> Result<LpCol, Error> {
        Self::validate_bound(bounds)?;
        Self::validate_coeff(obj)?;
        let next_col = TableKind::ModelVars.key_from_usize::<LpCol>(self.bounds.len())?;
        let mut seen: Vec<LpRow> = Vec::with_capacity(entries.len());
        for &(row, coeff) in entries {
            if row.index() >= self.row_bounds.len() {
                return Err(Error::DimensionMismatch);
            }
            Self::validate_coeff(coeff)?;
            if coeff != 0 {
                seen.push(row);
            }
        }
        seen.sort();
        for pair in seen.windows(2) {
            if let [prev, next] = pair
                && prev == next
            {
                return Err(Error::DuplicateEntry);
            }
        }
        let col = self.bounds.push(bounds)?;
        let obj_col = self.obj.push(obj)?;
        if col != next_col || col != obj_col {
            return Err(Error::DimensionMismatch);
        }
        for &(row, coeff) in entries {
            if coeff != 0 {
                self.entries.push((row, col, coeff));
            }
        }
        Ok(col)
    }

    /// Validates all accumulated data and returns the immutable [`Model`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyModel`] if no variables were added,
    /// [`Error::DuplicateEntry`] if duplicate matrix coordinates exist,
    /// [`Error::DimensionMismatch`] on inconsistent indices, or
    /// [`Error::CapacityExceeded`] if counts exceed `u32::MAX`.
    pub fn build(self) -> Result<Model, Error> {
        if self.bounds.is_empty() {
            return Err(Error::EmptyModel);
        }
        let matrix = self.build_matrix()?;
        Ok(Model {
            sense: self.sense,
            obj_offset: self.obj_offset,
            obj: self.obj,
            bounds: self.bounds,
            row_bounds: self.row_bounds,
            matrix,
        })
    }

    fn validate_coeff(coeff: i64) -> Result<(), Error> {
        if coeff == i64::MIN {
            Err(Error::InvalidCoefficient)
        } else {
            Ok(())
        }
    }

    fn validate_bound(interval: Interval<i64>) -> Result<(), Error> {
        let lower_bad = matches!(interval.lower(), Endpoint::Finite(value) if *value == i64::MIN);
        let upper_bad = matches!(interval.upper(), Endpoint::Finite(value) if *value == i64::MIN);
        if lower_bad || upper_bad {
            Err(Error::InvalidBound)
        } else {
            Ok(())
        }
    }

    fn build_matrix(&self) -> Result<Matrix<LpRow, LpCol, i64>, Error> {
        let row_count = self.row_bounds.len();
        let var_count = self.bounds.len();
        let row_count_u32 = TableKind::ModelRows.checked_len(row_count)?;
        let _ = TableKind::ModelVars.checked_len(var_count)?;
        let mut buckets: Vec<Vec<(LpRow, i64)>> = (0..var_count).map(|_| Vec::new()).collect();
        for &(row, col, coeff) in &self.entries {
            if row.index() >= row_count || col.index() >= var_count {
                return Err(Error::DimensionMismatch);
            }
            if coeff == 0 {
                continue;
            }
            let bucket = buckets
                .get_mut(col.index())
                .ok_or(Error::DimensionMismatch)?;
            bucket.push((row, coeff));
        }
        let mut by_col = Lines::with_capacity(row_count_u32, var_count, self.entries.len());
        for mut bucket in buckets {
            bucket.sort_by_key(|&(row, _)| row);
            for pair in bucket.windows(2) {
                if let [(prev, _), (next, _)] = pair
                    && prev == next
                {
                    return Err(Error::DuplicateEntry);
                }
            }
            let _ = by_col.push_line(bucket)?;
        }
        Ok(Matrix::from_columns(by_col)?)
    }
}

impl Default for Builder {
    fn default() -> Builder {
        Builder::new()
    }
}
