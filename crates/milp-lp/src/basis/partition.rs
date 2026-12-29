//! Extended column partition statuses, basis slot bijection, and cloneable snapshots.

use milp_core::coord::LpRow;
use milp_core::domain::{Coeff, Endpoint, Interval};
use milp_core::index::{CapacityError, IndexVec, TableKind};
use milp_core::invariant::{self, Origin};
use milp_core::units::Sign;

use crate::error::{BoundError, Error};
use crate::lp::{Col, ColumnKind, Position, ScaledRange};

/// Nonbasic column resting status relative to its bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NonbasicStatus {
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

impl NonbasicStatus {
    /// Returns `true` when the column rests on a lower, upper, or fixed bound.
    #[must_use]
    pub const fn is_at_bound(self) -> bool {
        matches!(self, Self::AtLower | Self::AtUpper | Self::Fixed)
    }

    /// Selects the canonical nonbasic status for exact interval `bounds`.
    #[must_use]
    pub fn default_for_bounds(bounds: Interval<Coeff>) -> Self {
        match (*bounds.lower(), *bounds.upper()) {
            (Endpoint::Finite(lo), Endpoint::Finite(hi)) if lo == hi => Self::Fixed,
            (Endpoint::Finite(_), _) => Self::AtLower,
            (Endpoint::Unbounded, Endpoint::Finite(_)) => Self::AtUpper,
            (Endpoint::Unbounded, Endpoint::Unbounded) => Self::Free,
        }
    }

    /// Clamps a nonbasic status to one valid for `range`, preserving already-valid statuses.
    #[must_use]
    pub(crate) fn sanitize(self, range: ScaledRange) -> Self {
        match (self, range.is_lower_finite(), range.is_upper_finite()) {
            _ if range.is_fixed() => Self::Fixed,
            (Self::AtUpper, _, true) | (_, false, true) => Self::AtUpper,
            (_, true, _) => Self::AtLower,
            (_, false, false) => Self::Free,
        }
    }

    /// Returns the resting endpoint value assigned to a nonbasic column under `self`, or `zero`
    /// for free/superbasic statuses.
    ///
    /// # Errors
    /// Returns [`Error::InvalidBound`] with [`BoundError::InvalidScaledRange`] if `self` requires
    /// a finite bound side that is unbounded in `bounds`.
    pub(crate) fn resting_endpoint<T: Copy>(
        self,
        bounds: Interval<T>,
        zero: T,
    ) -> Result<T, Error> {
        match self {
            Self::AtLower | Self::Fixed => bounds
                .lower()
                .as_finite()
                .copied()
                .ok_or(Error::InvalidBound(BoundError::InvalidScaledRange)),
            Self::AtUpper => bounds
                .upper()
                .as_finite()
                .copied()
                .ok_or(Error::InvalidBound(BoundError::InvalidScaledRange)),
            Self::Free | Self::SuperBasic => Ok(zero),
        }
    }

    /// Clamps a nonbasic status to one valid for exact interval `bounds`, preserving valid statuses.
    #[must_use]
    pub(crate) fn sanitize_exact(self, bounds: Interval<Coeff>) -> Self {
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
            Self::Fixed | Self::AtLower | Self::AtUpper | Self::Free | Self::SuperBasic => 0.0,
        }
    }

    /// Returns the improving step direction (`+1` or `-1`) when finite reduced cost `rc`
    /// violates dual feasibility past `tol`.
    #[must_use]
    pub fn entering_sign(self, rc: f64, tol: f64) -> Option<Sign> {
        match self {
            Self::AtLower if (-rc).total_cmp(&tol).is_gt() => Some(Sign::Pos),
            Self::AtUpper if rc.total_cmp(&tol).is_gt() => Some(Sign::Neg),
            Self::Free | Self::SuperBasic if rc.abs().total_cmp(&tol).is_gt() => {
                Some(Sign::from_bool(rc.total_cmp(&0.0).is_lt()))
            }
            Self::Fixed | Self::AtLower | Self::AtUpper | Self::Free | Self::SuperBasic => None,
        }
    }
}

/// Partition status of an extended column relative to the active simplex basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
    /// Column occupies the given slot inside the active basis.
    Basic(Position),
    /// Column is outside the active basis with a statically guaranteed [`NonbasicStatus`].
    Nonbasic(NonbasicStatus),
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
        matches!(self, Self::Nonbasic(_))
    }

    /// Returns `true` when the column rests on a lower, upper, or fixed bound.
    #[must_use]
    pub const fn is_at_bound(self) -> bool {
        match self {
            Self::Basic(_) => false,
            Self::Nonbasic(nb) => nb.is_at_bound(),
        }
    }

    /// Returns the occupied basis slot when `self` is [`Status::Basic`].
    #[must_use]
    pub const fn basis_position(self) -> Option<Position> {
        match self {
            Self::Basic(pos) => Some(pos),
            Self::Nonbasic(_) => None,
        }
    }

    /// Returns the nonbasic resting status when `self` is [`Status::Nonbasic`].
    #[must_use]
    pub const fn as_nonbasic(self) -> Option<NonbasicStatus> {
        match self {
            Self::Basic(_) => None,
            Self::Nonbasic(nb) => Some(nb),
        }
    }

    /// Returns the magnitude by which finite reduced cost `rc` violates dual feasibility past
    /// `tol`, or `0.0` when basic, dual-feasible, or non-applicable.
    #[must_use]
    pub fn dual_violation(self, rc: f64, tol: f64) -> f64 {
        match self {
            Self::Basic(_) => 0.0,
            Self::Nonbasic(nb) => nb.dual_violation(rc, tol),
        }
    }

    /// Returns the improving step direction (`+1` or `-1`) when finite reduced cost `rc`
    /// violates dual feasibility past `tol`.
    #[must_use]
    pub fn entering_sign(self, rc: f64, tol: f64) -> Option<Sign> {
        match self {
            Self::Basic(_) => None,
            Self::Nonbasic(nb) => nb.entering_sign(rc, tol),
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
    /// Creates an all-logical basis with structural columns initially placed at
    /// [`NonbasicStatus::AtLower`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] if `var_count + row_count` exceeds `u32::MAX`.
    pub(crate) fn logical(var_count: usize, row_count: usize) -> Result<Self, Error> {
        Self::from_nonbasic(
            std::iter::repeat_n(NonbasicStatus::AtLower, var_count),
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
        Self::from_nonbasic(
            bounds.map(NonbasicStatus::default_for_bounds),
            var_count,
            row_count,
        )
    }

    /// Creates an all-logical basis with caller-selected nonbasic structural statuses.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] on overflow or [`Error::DimensionMismatch`] if the iterator
    /// length differs from `var_count`.
    pub(crate) fn from_nonbasic(
        statuses: impl Iterator<Item = NonbasicStatus>,
        var_count: usize,
        row_count: usize,
    ) -> Result<Self, Error> {
        let total = Self::checked_total_cols(var_count, row_count)?;
        let mut basis_header = IndexVec::with_capacity(row_count);
        let mut col_status = IndexVec::with_capacity(total);

        for status in statuses {
            let _ = col_status.push(Status::Nonbasic(status))?;
        }
        if col_status.len() != var_count {
            return Err(Error::DimensionMismatch);
        }

        for row_idx in 0..row_count {
            let row = Self::row_from_usize(row_idx)?;
            let col = Col::logical(var_count, row)?;
            let pos = basis_header.push(col)?;
            let _ = col_status.push(Status::Basic(pos))?;
        }

        Ok(Self {
            basis_header,
            col_status,
        })
    }

    /// Restores a [`Partition`] from a privately constructed [`BasisSnapshot`].
    #[must_use]
    pub(crate) fn from_snapshot(snapshot: &BasisSnapshot) -> Self {
        let partition = Self {
            basis_header: snapshot.basic_cols.clone(),
            col_status: snapshot.col_status.clone(),
        };
        debug_assert!(partition.validate().is_ok());
        partition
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
    /// Validates both `pos`/`leaving` and `entering` before mutating any state.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `pos`, `leaving`, or `entering` is out of bounds,
    /// or [`Error::Invariant`] if `entering` is already basic.
    pub(crate) fn swap(
        &mut self,
        pos: Position,
        entering: Col,
        leaving_status: NonbasicStatus,
    ) -> Result<Col, Error> {
        let entering_state = self
            .col_status
            .get(entering)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if entering_state.is_basic() {
            return Err(invariant::Error::new(Origin::Simplex, "column is already basic").into());
        }
        let leaving = self
            .basis_header
            .get(pos)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if self.col_status.get(leaving).is_none() {
            return Err(Error::DimensionMismatch);
        }

        if let Some(header_slot) = self.basis_header.get_mut(pos) {
            *header_slot = entering;
        }
        if let Some(leaving_slot) = self.col_status.get_mut(leaving) {
            *leaving_slot = Status::Nonbasic(leaving_status);
        }
        if let Some(entering_slot) = self.col_status.get_mut(entering) {
            *entering_slot = Status::Basic(pos);
        }
        Ok(leaving)
    }

    /// Updates the status of a nonbasic column without changing the basis set.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `col` is out of range, or [`Error::Invariant`]
    /// if the current status is basic.
    pub(crate) fn set_nonbasic_status(
        &mut self,
        col: Col,
        status: NonbasicStatus,
    ) -> Result<(), Error> {
        let slot = self
            .col_status
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)?;
        if slot.is_basic() {
            return Err(invariant::Error::new(Origin::Simplex, "column is already basic").into());
        }
        *slot = Status::Nonbasic(status);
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
                col.classify(var_count, row_count),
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

    /// Clamps a single nonbasic column's status to one valid for `range` in `O(1)`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Partition::set_nonbasic_status`].
    pub(crate) fn sanitize_col_status(
        &mut self,
        col: Col,
        range: crate::lp::ScaledRange,
    ) -> Result<(), Error> {
        if let Some(nb) = self.status(col).and_then(Status::as_nonbasic) {
            let next = nb.sanitize(range);
            if next != nb {
                self.set_nonbasic_status(col, next)?;
            }
        }
        Ok(())
    }

    /// Clamps every nonbasic status in `self` to one valid for `lp`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] on column index overflow.
    pub(crate) fn sanitize_nonbasic_statuses(
        &mut self,
        lp: &crate::lp::ScaledLp,
    ) -> Result<(), Error> {
        for (idx, &range) in lp.bounds().as_slice().iter().enumerate() {
            let raw = u32::try_from(idx)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Columns, idx))?;
            self.sanitize_col_status(Col::new(raw), range)?;
        }
        Ok(())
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

    fn row_from_usize(index: usize) -> Result<LpRow, Error> {
        let raw = u32::try_from(index)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, index))?;
        Ok(LpRow::new(raw))
    }

    fn checked_total_cols(var_count: usize, row_count: usize) -> Result<usize, Error> {
        let total = var_count
            .checked_add(row_count)
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Columns, usize::MAX))?;
        let _ = u32::try_from(total)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Columns, total))?;
        Ok(total)
    }
}

/// Unified partition projection builder shared by basis crush, uncrush, and cut migration.
pub(crate) struct BasisProjector<'a> {
    part: Partition,
    target_var_count: usize,
    source_snap: &'a BasisSnapshot,
    free_slots: Vec<(Position, NonbasicStatus)>,
}

impl<'a> BasisProjector<'a> {
    /// Initializes a logical target partition from `target_var_bounds` ready to project
    /// nonbasic structurals, nonbasic logicals, and basic structurals from `source_snap`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] or [`Error::DimensionMismatch`] on invalid dimensions.
    pub(crate) fn new(
        target_var_bounds: impl Iterator<Item = Interval<Coeff>>,
        target_var_count: usize,
        target_row_count: usize,
        source_snap: &'a BasisSnapshot,
    ) -> Result<Self, Error> {
        let part =
            Partition::logical_with_bounds(target_var_bounds, target_var_count, target_row_count)?;
        Ok(Self {
            part,
            target_var_count,
            source_snap,
            free_slots: Vec::new(),
        })
    }

    /// Copies `src_col`'s nonbasic status (if nonbasic) onto `dst_col`, sanitized to `dst_bounds`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] or [`Error::InvalidModel`] on invalid columns.
    pub(crate) fn copy_nonbasic_var(
        &mut self,
        src_col: milp_core::coord::LpCol,
        dst_col: milp_core::coord::LpCol,
        dst_bounds: Interval<Coeff>,
    ) -> Result<(), Error> {
        let src = Col::structural(src_col);
        if let Some(nb) = self
            .source_snap
            .col_status()
            .get(src)
            .copied()
            .and_then(Status::as_nonbasic)
        {
            self.part
                .set_nonbasic_status(Col::structural(dst_col), nb.sanitize_exact(dst_bounds))?;
        }
        Ok(())
    }

    /// Records a target logical slot vacated by a surviving nonbasic source logical column.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] if the target logical column overflows `u32`.
    pub(crate) fn record_vacated_row(
        &mut self,
        src_logical: Col,
        dst_row: LpRow,
        dst_bounds: Interval<Coeff>,
    ) -> Result<(), Error> {
        if let Some(nb) = self
            .source_snap
            .col_status()
            .get(src_logical)
            .copied()
            .and_then(Status::as_nonbasic)
            && let Some(pos) = self
                .part
                .position_of(Col::logical(self.target_var_count, dst_row)?)
        {
            self.free_slots.push((pos, nb.sanitize_exact(dst_bounds)));
        }
        Ok(())
    }

    /// Swaps each target structural column yielded by `basic_targets` into the next vacated
    /// logical slot in canonical order and returns the completed [`Partition`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] or [`Error::InvalidModel`] if a swap violates
    /// bijection invariants.
    pub(crate) fn finish(
        mut self,
        basic_targets: impl IntoIterator<Item = milp_core::coord::LpCol>,
    ) -> Result<Partition, Error> {
        let mut slots = self.free_slots.into_iter();
        for dst_col in basic_targets {
            let Some((pos, leaving_status)) = slots.next() else {
                break;
            };
            let _ = self
                .part
                .swap(pos, Col::structural(dst_col), leaving_status)?;
        }
        Ok(self.part)
    }
}
