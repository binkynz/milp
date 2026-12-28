//! Validated incremental builder for [`super::Model`].

use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::sparse::{Lines, Matrix};

use super::Model;
use crate::error::Error;
use crate::slot::{self, Row, Var};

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

/// Incremental builder constructing a validated immutable [`Model`].
#[derive(Clone, Debug)]
pub struct Builder {
    sense: ObjSense,
    obj_offset: i64,
    obj: IndexVec<Var, i64>,
    bounds: IndexVec<Var, Interval<i64>>,
    row_bounds: IndexVec<Row, Interval<i64>>,
    entries: Vec<(Row, Var, i64)>,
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
        validate_coeff(offset)?;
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
    pub fn add_var(&mut self, bounds: Interval<i64>, obj: i64) -> Result<Var, Error> {
        validate_bound(bounds)?;
        validate_coeff(obj)?;
        let _ = slot::checked_len("model.vars", self.bounds.len())?;
        let var = self.bounds.push(bounds)?;
        let obj_var = self.obj.push(obj)?;
        if var != obj_var {
            return Err(Error::DimensionMismatch);
        }
        Ok(var)
    }

    /// Adds a constraint row with validated activity `bounds`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBound`] if a finite endpoint is `i64::MIN`, or
    /// [`Error::CapacityExceeded`] if the row count exceeds `u32::MAX`.
    pub fn add_row(&mut self, bounds: Interval<i64>) -> Result<Row, Error> {
        validate_bound(bounds)?;
        let _ = slot::checked_len("model.rows", self.row_bounds.len())?;
        Ok(self.row_bounds.push(bounds)?)
    }

    /// Appends a matrix entry `(row, var, coeff)`, ignoring exact zeros.
    ///
    /// Duplicate `(row, var)` pairs are rejected during [`Builder::build`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `row` or `var` was not yet added, or
    /// [`Error::InvalidCoefficient`] if `coeff == i64::MIN`.
    pub fn add_entry(&mut self, row: Row, var: Var, coeff: i64) -> Result<(), Error> {
        if row.index() >= self.row_bounds.len() || var.index() >= self.bounds.len() {
            return Err(Error::DimensionMismatch);
        }
        validate_coeff(coeff)?;
        if coeff != 0 {
            self.entries.push((row, var, coeff));
        }
        Ok(())
    }

    /// Atomically adds a constraint row together with its sparse `(var, coeff)` entries.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBound`], [`Error::InvalidCoefficient`],
    /// [`Error::DimensionMismatch`], [`Error::DuplicateEntry`], or
    /// [`Error::CapacityExceeded`] without mutating the builder on failure.
    pub fn add_row_with_entries(
        &mut self,
        bounds: Interval<i64>,
        entries: &[(Var, i64)],
    ) -> Result<Row, Error> {
        validate_bound(bounds)?;
        let next_row = slot::key_from_usize::<Row>("model.rows", self.row_bounds.len())?;
        let mut seen: Vec<Var> = Vec::with_capacity(entries.len());
        for &(var, coeff) in entries {
            if var.index() >= self.bounds.len() {
                return Err(Error::DimensionMismatch);
            }
            validate_coeff(coeff)?;
            if coeff != 0 {
                seen.push(var);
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
        for &(var, coeff) in entries {
            if coeff != 0 {
                self.entries.push((row, var, coeff));
            }
        }
        Ok(row)
    }

    /// Atomically adds a variable together with its sparse `(row, coeff)` column entries.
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
        entries: &[(Row, i64)],
    ) -> Result<Var, Error> {
        validate_bound(bounds)?;
        validate_coeff(obj)?;
        let next_var = slot::key_from_usize::<Var>("model.vars", self.bounds.len())?;
        let mut seen: Vec<Row> = Vec::with_capacity(entries.len());
        for &(row, coeff) in entries {
            if row.index() >= self.row_bounds.len() {
                return Err(Error::DimensionMismatch);
            }
            validate_coeff(coeff)?;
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
        let var = self.bounds.push(bounds)?;
        let obj_var = self.obj.push(obj)?;
        if var != obj_var || var != next_var {
            return Err(Error::DimensionMismatch);
        }
        for &(row, coeff) in entries {
            if coeff != 0 {
                self.entries.push((row, var, coeff));
            }
        }
        Ok(var)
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
        let matrix = Self::build_matrix(self.row_bounds.len(), self.bounds.len(), &self.entries)?;
        Ok(Model {
            sense: self.sense,
            obj_offset: self.obj_offset,
            obj: self.obj,
            bounds: self.bounds,
            row_bounds: self.row_bounds,
            matrix,
        })
    }

    fn build_matrix(
        row_count: usize,
        var_count: usize,
        entries: &[(Row, Var, i64)],
    ) -> Result<Matrix<Row, Var, i64>, Error> {
        let row_count_u32 = slot::checked_len("model.rows", row_count)?;
        let _ = slot::checked_len("model.vars", var_count)?;
        let mut buckets: Vec<Vec<(Row, i64)>> = (0..var_count).map(|_| Vec::new()).collect();
        for &(row, var, coeff) in entries {
            if row.index() >= row_count || var.index() >= var_count {
                return Err(Error::DimensionMismatch);
            }
            if coeff == 0 {
                continue;
            }
            let bucket = buckets
                .get_mut(var.index())
                .ok_or(Error::DimensionMismatch)?;
            bucket.push((row, coeff));
        }
        let mut by_col = Lines::with_capacity(row_count_u32, var_count, entries.len());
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
