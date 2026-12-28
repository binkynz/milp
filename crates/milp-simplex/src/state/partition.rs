//! Extended column classification, partition statuses, and basis bijection.

use milp_core::domain::{Endpoint, Interval};
use milp_core::index::IndexVec;

use crate::error::Error;
use crate::slot::{self, Col, Position, Row, Var};

/// Classification of an extended column index as structural variable or row logical.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColumnKind {
    /// Original decision variable `x[var]`.
    Structural(Var),
    /// Row logical activity variable `s[row] = sum_j A[row, j] x[j]`.
    Logical(Row),
}

/// Partition status of an extended column in the active simplex basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
    /// Column occupies the given slot inside the active basis.
    Basic {
        /// Active basis slot position.
        position: Position,
    },
    /// Nonbasic column fixed temporarily at its lower bound.
    AtLower,
    /// Nonbasic column fixed temporarily at its upper bound.
    AtUpper,
    /// Nonbasic free or interior column not resting on a bound.
    SuperBasic,
    /// Column with identical finite lower and upper bounds.
    Fixed,
}

impl Status {
    /// Returns `true` when the column belongs to the active basis.
    #[must_use]
    pub const fn is_basic(self) -> bool {
        matches!(self, Status::Basic { .. })
    }

    /// Returns `true` when the column is outside the active basis.
    #[must_use]
    pub const fn is_nonbasic(self) -> bool {
        !self.is_basic()
    }

    /// Returns `true` when the column rests on a lower, upper, or fixed bound.
    #[must_use]
    pub const fn is_at_bound(self) -> bool {
        matches!(self, Status::AtLower | Status::AtUpper | Status::Fixed)
    }

    /// Returns the basis slot position when `self` is [`Status::Basic`].
    #[must_use]
    pub const fn basis_position(self) -> Option<Position> {
        match self {
            Status::Basic { position } => Some(position),
            Status::AtLower | Status::AtUpper | Status::SuperBasic | Status::Fixed => None,
        }
    }

    /// Selects the canonical nonbasic status and resting `i64` value for `interval`.
    #[must_use]
    pub(crate) const fn default_nonbasic(interval: Interval<i64>) -> (Status, i64) {
        match (*interval.lower(), *interval.upper()) {
            (Endpoint::Finite(lo), Endpoint::Finite(hi)) if lo == hi => (Status::Fixed, lo),
            (Endpoint::Finite(lo), _) => (Status::AtLower, lo),
            (Endpoint::Unbounded, Endpoint::Finite(hi)) => (Status::AtUpper, hi),
            (Endpoint::Unbounded, Endpoint::Unbounded) => (Status::SuperBasic, 0),
        }
    }

    /// Returns the magnitude by which finite `rc` violates dual feasibility past `tol`,
    /// or `0.0` when feasible or non-applicable.
    ///
    /// Callers must verify `rc.is_finite()` before treating `0.0` as dual feasible.
    #[must_use]
    pub(crate) fn dual_violation(self, rc: f64, tol: f64) -> f64 {
        match self {
            Status::AtLower if (-rc).total_cmp(&tol).is_gt() => -rc,
            Status::AtUpper if rc.total_cmp(&tol).is_gt() => rc,
            Status::SuperBasic if rc.abs().total_cmp(&tol).is_gt() => rc.abs(),
            Status::AtLower
            | Status::AtUpper
            | Status::SuperBasic
            | Status::Basic { .. }
            | Status::Fixed => 0.0,
        }
    }

    /// Returns the improving step direction (`+1.0` or `-1.0`) when finite `rc`
    /// violates dual feasibility past `tol`.
    ///
    /// Callers must verify `rc.is_finite()` before treating `None` as dual feasible.
    #[must_use]
    pub(crate) fn entering_sign(self, rc: f64, tol: f64) -> Option<f64> {
        match self {
            Status::AtLower if (-rc).total_cmp(&tol).is_gt() => Some(1.0),
            Status::AtUpper if rc.total_cmp(&tol).is_gt() => Some(-1.0),
            Status::SuperBasic if rc.abs().total_cmp(&tol).is_gt() => {
                Some(if rc.total_cmp(&0.0).is_lt() {
                    1.0
                } else {
                    -1.0
                })
            }
            Status::AtLower
            | Status::AtUpper
            | Status::SuperBasic
            | Status::Basic { .. }
            | Status::Fixed => None,
        }
    }
}

/// Converts a structural [`Var`] into its extended [`Col`] index.
#[cfg_attr(
    dylint_lib = "milp_dylint",
    expect(
        orphan_free_fn,
        reason = "public index mapping helper bridging Var and Col"
    )
)]
#[inline]
#[must_use]
pub const fn structural_col(var: Var) -> Col {
    Col::new(var.get())
}

/// Converts a row logical [`Row`] into its extended [`Col`] index.
///
/// # Errors
///
/// Returns [`Error::CapacityExceeded`] when `var_count + row.index()` exceeds `u32::MAX`.
#[cfg_attr(
    dylint_lib = "milp_dylint",
    expect(
        orphan_free_fn,
        reason = "public index mapping helper bridging Row and Col"
    )
)]
#[inline]
pub fn logical_col(var_count: usize, row: Row) -> Result<Col, Error> {
    let raw = var_count
        .checked_add(row.index())
        .ok_or(Error::CapacityExceeded {
            kind: "state.cols",
            count: usize::MAX,
            max: u32::MAX,
        })?;
    slot::key_from_usize("state.cols", raw)
}

/// Classifies `col` as structural or logical given `var_count`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] when `col` is outside `0..var_count + row_count`.
pub fn classify_col(var_count: usize, row_count: usize, col: Col) -> Result<ColumnKind, Error> {
    let idx = col.index();
    if idx < var_count {
        return Ok(ColumnKind::Structural(slot::key_from_usize(
            "state.vars",
            idx,
        )?));
    }
    let row_idx = idx - var_count;
    if row_idx < row_count {
        return Ok(ColumnKind::Logical(slot::key_from_usize(
            "state.rows",
            row_idx,
        )?));
    }
    Err(Error::DimensionMismatch)
}

/// Checked total extended column count (`var_count + row_count <= u32::MAX`).
pub(super) fn checked_col_count(var_count: usize, row_count: usize) -> Result<usize, Error> {
    let total = var_count
        .checked_add(row_count)
        .ok_or(Error::CapacityExceeded {
            kind: "state.cols",
            count: usize::MAX,
            max: u32::MAX,
        })?;
    let _ = slot::checked_len("state.cols", total)?;
    Ok(total)
}

/// Bijection between active basis slots [`Position`] and extended columns [`Col`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Partition {
    var_count: usize,
    row_count: usize,
    basic_cols: IndexVec<Position, Col>,
    col_status: IndexVec<Col, Status>,
}

impl Partition {
    /// Creates an initial all-logical basis with structural columns placed at a valid bound.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CapacityExceeded`] when `var_count + row_count` exceeds `u32::MAX`.
    pub fn new_logical(
        bounds: &IndexVec<Var, Interval<i64>>,
        row_count: usize,
    ) -> Result<Partition, Error> {
        let var_count = bounds.len();
        let col_count = checked_col_count(var_count, row_count)?;
        let mut basic_cols: IndexVec<Position, Col> = IndexVec::with_capacity(row_count);
        let mut col_status: IndexVec<Col, Status> = IndexVec::with_capacity(col_count);

        for (_, interval) in bounds.iter() {
            let status = Status::default_nonbasic(*interval).0;
            let _ = col_status.push(status)?;
        }

        for row_idx in 0..row_count {
            let row = slot::key_from_usize::<Row>("state.rows", row_idx)?;
            let col = logical_col(var_count, row)?;
            let position = basic_cols.push(col)?;
            let _ = col_status.push(Status::Basic { position })?;
        }

        Ok(Partition {
            var_count,
            row_count,
            basic_cols,
            col_status,
        })
    }

    /// Returns the number of structural variables.
    #[must_use]
    pub const fn var_count(&self) -> usize {
        self.var_count
    }

    /// Returns the number of constraint rows (and basis slots).
    #[must_use]
    pub const fn row_count(&self) -> usize {
        self.row_count
    }

    /// Returns the total number of extended columns (`var_count + row_count`).
    #[must_use]
    pub fn col_count(&self) -> usize {
        self.col_status.len()
    }

    /// Returns the column table indexed by basis [`Position`].
    #[must_use]
    pub const fn basic_cols(&self) -> &IndexVec<Position, Col> {
        &self.basic_cols
    }

    /// Returns the status table indexed by extended [`Col`].
    #[must_use]
    pub const fn col_status(&self) -> &IndexVec<Col, Status> {
        &self.col_status
    }

    /// Returns the column occupying basis slot `position`.
    #[must_use]
    pub fn basic_col(&self, position: Position) -> Option<Col> {
        self.basic_cols.get(position).copied()
    }

    /// Returns the partition status of `col`.
    #[must_use]
    pub fn status(&self, col: Col) -> Option<Status> {
        self.col_status.get(col).copied()
    }

    /// Returns the basis slot position of `col` if it is currently basic.
    #[must_use]
    pub fn position_of(&self, col: Col) -> Option<Position> {
        self.status(col).and_then(Status::basis_position)
    }

    /// Returns `true` when `col` is currently in the active basis.
    #[must_use]
    pub fn is_basic(&self, col: Col) -> bool {
        self.status(col).is_some_and(Status::is_basic)
    }

    /// Updates the partition when `entering` replaces the column at `position`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `position` or `entering` is out of range,
    /// or [`Error::NumericalFailure`] if `entering` is already basic or `leaving_status`
    /// is [`Status::Basic`].
    pub fn pivot(
        &mut self,
        position: Position,
        entering: Col,
        leaving_status: Status,
    ) -> Result<Col, Error> {
        if leaving_status.is_basic() {
            return Err(Error::NumericalFailure {
                stage: "partition_pivot",
            });
        }
        let entering_status = self
            .col_status
            .get(entering)
            .ok_or(Error::DimensionMismatch)?;
        if entering_status.is_basic() {
            return Err(Error::NumericalFailure {
                stage: "partition_pivot",
            });
        }
        let basic_slot = self
            .basic_cols
            .get_mut(position)
            .ok_or(Error::DimensionMismatch)?;
        let leaving = *basic_slot;
        *basic_slot = entering;

        let leaving_entry = self
            .col_status
            .get_mut(leaving)
            .ok_or(Error::DimensionMismatch)?;
        *leaving_entry = leaving_status;

        let entering_entry = self
            .col_status
            .get_mut(entering)
            .ok_or(Error::DimensionMismatch)?;
        *entering_entry = Status::Basic { position };

        Ok(leaving)
    }

    /// Sets the nonbasic status of `col` without altering the active basis.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `col` is out of bounds, or
    /// [`Error::NumericalFailure`] if `col` is basic or `next` is [`Status::Basic`].
    pub fn set_nonbasic_status(&mut self, col: Col, next: Status) -> Result<(), Error> {
        if next.is_basic() {
            return Err(Error::NumericalFailure {
                stage: "partition_status",
            });
        }
        let slot = self
            .col_status
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)?;
        if slot.is_basic() {
            return Err(Error::NumericalFailure {
                stage: "partition_status",
            });
        }
        *slot = next;
        Ok(())
    }

    /// Verifies that `basic_cols` and `col_status` form a consistent bijection.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if counts or back-pointers disagree.
    pub fn verify(&self) -> Result<(), Error> {
        if self.basic_cols.len() != self.row_count
            || self.col_status.len() != self.var_count.saturating_add(self.row_count)
        {
            return Err(Error::DimensionMismatch);
        }
        let mut basic_seen = 0_usize;
        for (pos, &col) in self.basic_cols.iter() {
            if self.col_status.get(col).copied() != Some(Status::Basic { position: pos }) {
                return Err(Error::DimensionMismatch);
            }
        }
        for (col, &status) in self.col_status.iter() {
            if let Status::Basic { position } = status {
                if self.basic_cols.get(position).copied() != Some(col) {
                    return Err(Error::DimensionMismatch);
                }
                basic_seen = basic_seen.saturating_add(1);
            }
        }
        if basic_seen != self.row_count {
            return Err(Error::DimensionMismatch);
        }
        Ok(())
    }
}
