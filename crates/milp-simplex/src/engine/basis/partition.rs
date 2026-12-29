//! Extended column partition statuses, basis slot bijection, and cloneable snapshots.

use milp_core::domain::{Endpoint, Interval};
use milp_core::index::{CapacityError, IndexVec, TableKind};

use crate::engine::lp::ScaledRange;
use crate::engine::types::{
    Coeff, Col, ColumnKind, Error, LpRow, ModelError, Position, classify_col, logical_col,
};

/// Partition status of an extended column relative to the active simplex basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
    /// Column occupies the given slot inside the active basis.
    Basic(Position),
    /// Nonbasic column resting at its finite lower bound.
    AtLower,
    /// Nonbasic column resting at its finite upper bound.
    AtUpper,
    /// Nonbasic column with equal finite lower and upper bounds.
    Fixed,
    /// Nonbasic column with neither side bounded.
    Free,
    /// Nonbasic interior column not resting on a bound.
    SuperBasic,
}

impl Status {
    /// Returns `true` when the column belongs to the active basis.
    #[must_use]
    pub const fn is_basic(self) -> bool {
        matches!(self, Self::Basic(_))
    }

    /// Returns `true` when the column is outside the active basis.
    #[must_use]
    pub const fn is_nonbasic(self) -> bool {
        !self.is_basic()
    }

    /// Returns `true` when the column rests on a lower, upper, or fixed bound.
    #[must_use]
    pub const fn is_at_bound(self) -> bool {
        matches!(self, Self::AtLower | Self::AtUpper | Self::Fixed)
    }

    /// Returns the occupied basis slot when `self` is [`Status::Basic`].
    #[must_use]
    pub const fn basis_position(self) -> Option<Position> {
        match self {
            Self::Basic(pos) => Some(pos),
            Self::AtLower | Self::AtUpper | Self::Fixed | Self::Free | Self::SuperBasic => None,
        }
    }

    /// Selects the canonical nonbasic status for exact interval `bounds`.
    #[must_use]
    pub fn default_nonbasic(bounds: Interval<Coeff>) -> Self {
        match (*bounds.lower(), *bounds.upper()) {
            (Endpoint::Finite(lo), Endpoint::Finite(hi)) if lo == hi => Self::Fixed,
            (Endpoint::Finite(_), _) => Self::AtLower,
            (Endpoint::Unbounded, Endpoint::Finite(_)) => Self::AtUpper,
            (Endpoint::Unbounded, Endpoint::Unbounded) => Self::Free,
        }
    }

    /// Clamps a nonbasic status to one valid for `range`, preserving already-valid statuses.
    #[must_use]
    pub(crate) fn sanitize_nonbasic(self, range: ScaledRange) -> Self {
        match (self, range.is_lower_finite(), range.is_upper_finite()) {
            _ if range.is_fixed() => Self::Fixed,
            (Self::AtUpper, _, true) | (_, false, true) => Self::AtUpper,
            (_, true, _) => Self::AtLower,
            (_, false, false) => Self::Free,
        }
    }

    /// Clamps a nonbasic status to one valid for exact interval `bounds`, preserving valid statuses.
    #[must_use]
    pub(crate) fn sanitize_nonbasic_exact(self, bounds: Interval<Coeff>) -> Self {
        match (self, bounds.lower().as_finite(), bounds.upper().as_finite()) {
            (_, Some(lo), Some(hi)) if lo == hi => Self::Fixed,
            (Self::AtUpper, _, Some(_)) | (_, None, Some(_)) => Self::AtUpper,
            (_, Some(_), _) => Self::AtLower,
            (_, None, None) => Self::Free,
        }
    }

    /// Returns the magnitude by which finite reduced cost `rc` violates dual feasibility past
    /// `tol`, or `0.0` when dual-feasible or non-applicable.
    #[must_use]
    pub fn dual_violation(self, rc: f64, tol: f64) -> f64 {
        match self {
            Self::AtLower if (-rc).total_cmp(&tol).is_gt() => -rc,
            Self::AtUpper if rc.total_cmp(&tol).is_gt() => rc,
            Self::Free | Self::SuperBasic if rc.abs().total_cmp(&tol).is_gt() => rc.abs(),
            Self::Basic(_)
            | Self::Fixed
            | Self::AtLower
            | Self::AtUpper
            | Self::Free
            | Self::SuperBasic => 0.0,
        }
    }

    /// Returns the improving step direction (`+1.0` or `-1.0`) when finite reduced cost `rc`
    /// violates dual feasibility past `tol`.
    #[must_use]
    pub fn entering_sign(self, rc: f64, tol: f64) -> Option<f64> {
        match self {
            Self::AtLower if (-rc).total_cmp(&tol).is_gt() => Some(1.0),
            Self::AtUpper if rc.total_cmp(&tol).is_gt() => Some(-1.0),
            Self::Free | Self::SuperBasic if rc.abs().total_cmp(&tol).is_gt() => {
                Some(if rc.total_cmp(&0.0).is_lt() {
                    1.0
                } else {
                    -1.0
                })
            }
            Self::Basic(_)
            | Self::Fixed
            | Self::AtLower
            | Self::AtUpper
            | Self::Free
            | Self::SuperBasic => None,
        }
    }
}

/// Compact cloneable basis snapshot suitable for branch-and-bound warm starts and probes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BasisSnapshot {
    basic_cols: IndexVec<Position, Col>,
    col_status: IndexVec<Col, Status>,
}

impl BasisSnapshot {
    /// Columns occupying each basis slot.
    #[must_use]
    pub const fn basic_cols(&self) -> &IndexVec<Position, Col> {
        &self.basic_cols
    }

    /// Partition statuses for all extended columns.
    #[must_use]
    pub const fn col_status(&self) -> &IndexVec<Col, Status> {
        &self.col_status
    }

    /// Number of basis rows in the snapshot.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.basic_cols.len()
    }

    /// Number of extended columns in the snapshot.
    #[must_use]
    pub fn col_count(&self) -> usize {
        self.col_status.len()
    }
}

/// Bijection between active basis slots [`Position`] and extended columns [`Col`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Partition {
    basis_header: IndexVec<Position, Col>,
    col_status: IndexVec<Col, Status>,
}

impl Partition {
    /// Creates an all-logical basis with structural columns initially placed at [`Status::AtLower`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] if `var_count + row_count` exceeds `u32::MAX`.
    pub(crate) fn logical(var_count: usize, row_count: usize) -> Result<Self, Error> {
        Self::from_nonbasic(
            std::iter::repeat_n(Status::AtLower, var_count),
            var_count,
            row_count,
        )
    }

    /// Creates an all-logical basis assigning each structural column its canonical nonbasic status
    /// from exact `bounds`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] on `u32` overflow or [`Error::DimensionMismatch`] if `bounds`
    /// does not yield exactly `var_count` items.
    pub(crate) fn logical_with_bounds(
        bounds: impl Iterator<Item = Interval<Coeff>>,
        var_count: usize,
        row_count: usize,
    ) -> Result<Self, Error> {
        Self::from_nonbasic(bounds.map(Status::default_nonbasic), var_count, row_count)
    }

    /// Creates an all-logical basis with caller-selected nonbasic structural statuses.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] on overflow, [`Error::InvalidModel`] if any supplied status is
    /// basic, or [`Error::DimensionMismatch`] if the iterator length differs from `var_count`.
    pub(crate) fn from_nonbasic(
        statuses: impl Iterator<Item = Status>,
        var_count: usize,
        row_count: usize,
    ) -> Result<Self, Error> {
        let total = checked_total_cols(var_count, row_count)?;
        let mut basis_header = IndexVec::with_capacity(row_count);
        let mut col_status = IndexVec::with_capacity(total);

        for status in statuses {
            if status.is_basic() {
                return Err(Error::InvalidModel(ModelError::ExpectedNonbasicStatus));
            }
            let _ = col_status.push(status)?;
        }
        if col_status.len() != var_count {
            return Err(Error::DimensionMismatch);
        }

        for row_idx in 0..row_count {
            let row = row_from_usize(row_idx)?;
            let col = logical_col(var_count, row)?;
            let pos = basis_header.push(col)?;
            let _ = col_status.push(Status::Basic(pos))?;
        }

        Ok(Self {
            basis_header,
            col_status,
        })
    }

    /// Restores and validates a [`Partition`] from `snapshot`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `snapshot` does not form a valid bijection.
    pub(crate) fn from_snapshot(snapshot: &BasisSnapshot) -> Result<Self, Error> {
        let partition = Self {
            basis_header: snapshot.basic_cols.clone(),
            col_status: snapshot.col_status.clone(),
        };
        partition.validate()?;
        Ok(partition)
    }

    /// Captures a cloneable [`BasisSnapshot`] of this partition.
    #[must_use]
    pub(crate) fn snapshot(&self) -> BasisSnapshot {
        BasisSnapshot {
            basic_cols: self.basis_header.clone(),
            col_status: self.col_status.clone(),
        }
    }

    /// Exchanges the column currently at `pos` with nonbasic `entering`, marking the leaving
    /// column with `leaving_status` and returning it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `pos` or `entering` is out of bounds, or
    /// [`Error::InvalidModel`] if `leaving_status` is basic or `entering` is already basic.
    pub(crate) fn swap(
        &mut self,
        pos: Position,
        entering: Col,
        leaving_status: Status,
    ) -> Result<Col, Error> {
        if leaving_status.is_basic() {
            return Err(Error::InvalidModel(ModelError::ExpectedNonbasicStatus));
        }
        let entering_state = self
            .col_status
            .get(entering)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if entering_state.is_basic() {
            return Err(Error::InvalidModel(ModelError::ColumnAlreadyBasic));
        }
        let header_slot = self
            .basis_header
            .get_mut(pos)
            .ok_or(Error::DimensionMismatch)?;
        let leaving = *header_slot;
        *header_slot = entering;

        *self
            .col_status
            .get_mut(leaving)
            .ok_or(Error::DimensionMismatch)? = leaving_status;
        *self
            .col_status
            .get_mut(entering)
            .ok_or(Error::DimensionMismatch)? = Status::Basic(pos);
        Ok(leaving)
    }

    /// Updates the status of a nonbasic column without changing the basis set.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `col` is out of range, or [`Error::InvalidModel`]
    /// if either the current or requested status is basic.
    pub(crate) fn set_nonbasic_status(&mut self, col: Col, status: Status) -> Result<(), Error> {
        if status.is_basic() {
            return Err(Error::InvalidModel(ModelError::ExpectedNonbasicStatus));
        }
        let slot = self
            .col_status
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)?;
        if slot.is_basic() {
            return Err(Error::InvalidModel(ModelError::ColumnAlreadyBasic));
        }
        *slot = status;
        Ok(())
    }

    /// Column currently occupying basis slot `pos`.
    #[must_use]
    pub(crate) fn basic_col(&self, pos: Position) -> Option<Col> {
        self.basis_header.get(pos).copied()
    }

    /// Header mapping each basis slot to its basic column.
    #[must_use]
    pub(crate) const fn basic_cols(&self) -> &IndexVec<Position, Col> {
        &self.basis_header
    }

    /// Current status of extended column `col`.
    #[must_use]
    pub(crate) fn status(&self, col: Col) -> Option<Status> {
        self.col_status.get(col).copied()
    }

    /// Status table indexed by extended column.
    #[must_use]
    pub(crate) const fn col_status(&self) -> &IndexVec<Col, Status> {
        &self.col_status
    }

    /// Basis slot occupied by `col`, if basic.
    #[must_use]
    pub(crate) fn position_of(&self, col: Col) -> Option<Position> {
        self.status(col).and_then(Status::basis_position)
    }

    /// Returns `true` when `col` is currently basic.
    #[must_use]
    pub(crate) fn is_basic(&self, col: Col) -> bool {
        self.status(col).is_some_and(Status::is_basic)
    }

    /// Number of structural variables (`col_count - row_count`).
    #[must_use]
    pub(crate) fn var_count(&self) -> usize {
        self.col_status
            .len()
            .saturating_sub(self.basis_header.len())
    }

    /// Returns `true` when every basic column is a logical (slack/surplus) column.
    #[must_use]
    pub(crate) fn is_all_logical(&self) -> bool {
        let var_count = self.var_count();
        let row_count = self.row_count();
        self.basis_header.iter().all(|(_, &col)| {
            matches!(
                classify_col(var_count, row_count, col),
                Some(ColumnKind::Logical(_))
            )
        })
    }

    /// Number of constraint rows (and basis slots).
    #[must_use]
    pub(crate) fn row_count(&self) -> usize {
        self.basis_header.len()
    }

    pub(super) fn row_count_u32(&self) -> u32 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "IndexVec<Position, _> enforces length <= u32::MAX"
        )]
        {
            self.basis_header.len() as u32
        }
    }

    /// Total number of extended columns (`var_count + row_count`).
    #[must_use]
    pub(crate) fn col_count(&self) -> usize {
        self.col_status.len()
    }

    /// Total number of extended columns as `u32`.
    #[must_use]
    pub(crate) fn col_count_u32(&self) -> u32 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "IndexVec<Col, _> enforces length <= u32::MAX"
        )]
        {
            self.col_status.len() as u32
        }
    }

    /// Verifies that `basis_header` and `col_status` form a consistent bijection.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if lengths are inconsistent or any bijection link
    /// disagrees.
    pub(crate) fn validate(&self) -> Result<(), Error> {
        let row_count = self.basis_header.len();
        if self.col_status.len() < row_count {
            return Err(Error::DimensionMismatch);
        }
        for (pos, &col) in self.basis_header.iter() {
            if self.col_status.get(col).copied() != Some(Status::Basic(pos)) {
                return Err(Error::DimensionMismatch);
            }
        }
        let mut basic_seen = 0_usize;
        for (col, &status) in self.col_status.iter() {
            if let Status::Basic(pos) = status {
                if self.basis_header.get(pos).copied() != Some(col) {
                    return Err(Error::DimensionMismatch);
                }
                basic_seen = basic_seen.saturating_add(1);
            }
        }
        if basic_seen != row_count {
            return Err(Error::DimensionMismatch);
        }
        Ok(())
    }
}

fn row_from_usize(index: usize) -> Result<LpRow, Error> {
    let raw =
        u32::try_from(index).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, index))?;
    Ok(LpRow::new(raw))
}

fn checked_total_cols(var_count: usize, row_count: usize) -> Result<usize, Error> {
    let total = var_count
        .checked_add(row_count)
        .ok_or_else(|| CapacityError::u32_overflow(TableKind::Columns, usize::MAX))?;
    let _ =
        u32::try_from(total).map_err(|_| CapacityError::u32_overflow(TableKind::Columns, total))?;
    Ok(total)
}
