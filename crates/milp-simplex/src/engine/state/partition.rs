//! Extended column partition statuses and basis slot bijection.
//!
//! [`Partition`] stores only `basic_cols` and `col_status` (no redundant row or variable
//! counts) and maintains a strict bijection between basis slots [`Position`] and basic
//! extended columns [`Col`].

use milp_core::domain::{Endpoint, Interval};
use milp_core::index::{BitSet, IndexVec};
use milp_core::sparse::Scattered;

use crate::error::{Error, Stage, TableKind};
use crate::slot::{Col, LpRow, Position};
pub(crate) use crate::slot::{ColumnKind, classify_col, logical_col, structural_col};

/// Partition status of an extended column in the active simplex basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Status {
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
    pub(crate) const fn is_basic(self) -> bool {
        matches!(self, Status::Basic { .. })
    }

    /// Returns `true` when the column is outside the active basis.
    #[must_use]
    pub(crate) const fn is_nonbasic(self) -> bool {
        !self.is_basic()
    }

    /// Returns `true` when the column rests on a lower, upper, or fixed bound.
    #[must_use]
    pub(crate) const fn is_at_bound(self) -> bool {
        matches!(self, Status::AtLower | Status::AtUpper | Status::Fixed)
    }

    /// Returns the basis slot position when `self` is [`Status::Basic`].
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn basis_position(self) -> Option<Position> {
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

/// Bijection between active basis slots [`Position`] and extended columns [`Col`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Partition {
    basic_cols: IndexVec<Position, Col>,
    col_status: IndexVec<Col, Status>,
}

impl Partition {
    /// Creates an initial all-logical basis with structural columns placed at a valid bound.
    pub(crate) fn new_logical(
        bounds: impl Iterator<Item = Interval<i64>>,
        var_count: usize,
        row_count: usize,
    ) -> Result<Partition, Error> {
        let col_count = Col::checked_total(var_count, row_count)?.index();
        let mut basic_cols: IndexVec<Position, Col> = IndexVec::with_capacity(row_count);
        let mut col_status: IndexVec<Col, Status> = IndexVec::with_capacity(col_count);

        for interval in bounds {
            let status = Status::default_nonbasic(interval).0;
            let _ = col_status.push(status)?;
        }
        if col_status.len() != var_count {
            return Err(Error::DimensionMismatch);
        }

        for row_idx in 0..row_count {
            let row = TableKind::StateRows.key_from_usize::<LpRow>(row_idx)?;
            let col = logical_col(var_count, row)?;
            let position = basic_cols.push(col)?;
            let _ = col_status.push(Status::Basic { position })?;
        }

        Ok(Partition {
            basic_cols,
            col_status,
        })
    }

    /// Creates an initial all-logical basis with caller-selected nonbasic structural statuses.
    pub(crate) fn from_nonbasic(
        statuses: impl Iterator<Item = Status>,
        var_count: usize,
        row_count: usize,
    ) -> Result<Partition, Error> {
        let col_count = Col::checked_total(var_count, row_count)?.index();
        let mut basic_cols: IndexVec<Position, Col> = IndexVec::with_capacity(row_count);
        let mut col_status: IndexVec<Col, Status> = IndexVec::with_capacity(col_count);

        for status in statuses {
            if status.is_basic() {
                return Err(Error::NumericalFailure {
                    stage: Stage::PartitionStatus,
                });
            }
            let _ = col_status.push(status)?;
        }
        if col_status.len() != var_count {
            return Err(Error::DimensionMismatch);
        }

        for row_idx in 0..row_count {
            let row = TableKind::StateRows.key_from_usize::<LpRow>(row_idx)?;
            let col = logical_col(var_count, row)?;
            let position = basic_cols.push(col)?;
            let _ = col_status.push(Status::Basic { position })?;
        }

        Ok(Partition {
            basic_cols,
            col_status,
        })
    }

    /// Returns the number of structural variables (`col_count - row_count`).
    #[must_use]
    pub(crate) fn var_count(&self) -> usize {
        self.col_status.len().saturating_sub(self.basic_cols.len())
    }

    /// Returns the number of constraint rows (and basis slots).
    #[must_use]
    pub(crate) fn row_count(&self) -> usize {
        self.basic_cols.len()
    }

    /// Returns the total number of extended columns (`var_count + row_count`).
    #[must_use]
    pub(crate) fn col_count(&self) -> usize {
        self.col_status.len()
    }

    /// Returns the column table indexed by basis [`Position`].
    #[must_use]
    pub(crate) const fn basic_cols(&self) -> &IndexVec<Position, Col> {
        &self.basic_cols
    }

    /// Returns the status table indexed by extended [`Col`].
    #[must_use]
    pub(crate) const fn col_status(&self) -> &IndexVec<Col, Status> {
        &self.col_status
    }

    /// Returns the column occupying basis slot `position`.
    #[must_use]
    pub(crate) fn basic_col(&self, position: Position) -> Option<Col> {
        self.basic_cols.get(position).copied()
    }

    /// Returns the partition status of `col`.
    #[must_use]
    pub(crate) fn status(&self, col: Col) -> Option<Status> {
        self.col_status.get(col).copied()
    }

    /// Returns the basis slot position of `col` if it is currently basic.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn position_of(&self, col: Col) -> Option<Position> {
        self.status(col).and_then(Status::basis_position)
    }

    /// Returns `true` when `col` is currently in the active basis.
    #[must_use]
    pub(crate) fn is_basic(&self, col: Col) -> bool {
        self.status(col).is_some_and(Status::is_basic)
    }

    /// Returns `true` when every basic column is a logical slack variable.
    #[must_use]
    pub(crate) fn is_all_logical(&self) -> bool {
        let var_count = self.var_count();
        self.basic_cols
            .as_slice()
            .iter()
            .all(|col| col.index() >= var_count)
    }

    /// Updates the partition when `entering` replaces the column at `position`.
    pub(crate) fn pivot(
        &mut self,
        position: Position,
        entering: Col,
        leaving_status: Status,
    ) -> Result<Col, Error> {
        if leaving_status.is_basic() {
            return Err(Error::NumericalFailure {
                stage: Stage::PartitionPivot,
            });
        }
        let entering_status = self
            .col_status
            .get(entering)
            .ok_or(Error::DimensionMismatch)?;
        if entering_status.is_basic() {
            return Err(Error::NumericalFailure {
                stage: Stage::PartitionPivot,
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
    pub(crate) fn set_nonbasic_status(&mut self, col: Col, next: Status) -> Result<(), Error> {
        if next.is_basic() {
            return Err(Error::NumericalFailure {
                stage: Stage::PartitionStatus,
            });
        }
        let slot = self
            .col_status
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)?;
        if slot.is_basic() {
            return Err(Error::NumericalFailure {
                stage: Stage::PartitionStatus,
            });
        }
        *slot = next;
        Ok(())
    }

    /// Returns `Some(1.0)` when `self` has a unit logical column at `pos`.
    pub(crate) fn singleton_row_norm_sq(
        &self,
        var_count: usize,
        row_count: usize,
        pos: Position,
    ) -> Option<f64> {
        let col = self.basic_col(pos)?;
        match classify_col(var_count, row_count, col) {
            Ok(ColumnKind::Logical(_)) => Some(1.0),
            Ok(ColumnKind::Structural(_)) | Err(_) => None,
        }
    }

    /// Resizes `framework` to match `self.col_count()` and resets Devex membership.
    pub(crate) fn reset_devex_framework(
        &self,
        framework: &mut BitSet<Col>,
        mark_basic: bool,
    ) -> Result<(), Error> {
        let col_count = TableKind::StateCols.checked_len(self.col_count())?;
        framework.resize(col_count);
        framework.clear();
        for (col, status) in self.col_status().iter() {
            if status.is_basic() == mark_basic {
                let _ = framework.insert(col);
            }
        }
        Ok(())
    }

    /// Computes squared length of `row_vals` restricted to columns present in `framework`,
    /// optionally counting `leaving` with unit entry `1.0`.
    pub(crate) fn framework_norm_sq(
        framework: &BitSet<Col>,
        leaving: Option<Col>,
        row_vals: &Scattered<Col>,
    ) -> Result<f64, Error> {
        let mut norm_sq = if leaving.is_some_and(|col| framework.contains(col)) {
            1.0
        } else {
            0.0
        };
        for &col in row_vals.touched() {
            if framework.contains(col) {
                let entry = row_vals.get(col).ok_or(Error::DimensionMismatch)?;
                norm_sq += entry * entry;
            }
        }
        Ok(norm_sq)
    }

    /// Verifies that `basic_cols` and `col_status` form a consistent bijection.
    #[cfg(test)]
    pub(crate) fn verify(&self) -> Result<(), Error> {
        let row_count = self.row_count();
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
        if basic_seen != row_count {
            return Err(Error::DimensionMismatch);
        }
        Ok(())
    }
}
