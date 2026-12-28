//! Column ranges enforced by the dual engine: working bounds or Phase I boxes.

use milp_core::domain::Interval;

use crate::engine::bound::WorkingView;
use crate::engine::scale::Scaling;
use crate::engine::state::Status;
use crate::error::{Error, Stage};
use crate::slot::Col;

/// Scaled bounds enforced on one column during the current phase.
#[derive(Clone, Copy, Debug)]
pub(super) struct ColumnRange {
    pub(super) lower: Option<f64>,
    pub(super) upper: Option<f64>,
    pub(super) is_fixed: bool,
}

impl ColumnRange {
    /// Reads the working bounds of `col` from `view` under `scaling`.
    pub(super) fn working(
        view: WorkingView<'_>,
        scaling: &Scaling,
        col: Col,
    ) -> Result<ColumnRange, Error> {
        let (lower, upper) = view.scaled_col_bounds(col, scaling)?;
        Ok(ColumnRange {
            lower,
            upper,
            is_fixed: view.ext_col_bounds(col)?.is_fixed(),
        })
    }

    /// Returns the distance between two finite bounds.
    pub(super) fn width(&self) -> Option<f64> {
        Some(self.upper? - self.lower?)
    }

    /// Returns the value a nonbasic column takes in `status`, with free columns at zero.
    pub(super) fn resting(&self, status: Status) -> Result<f64, Error> {
        match status {
            Status::AtLower | Status::Fixed => self.lower,
            Status::AtUpper => self.upper,
            Status::SuperBasic => Some(0.0),
            Status::Basic { .. } => None,
        }
        .ok_or(Error::NumericalFailure {
            stage: Stage::DualRestingBound,
        })
    }

    /// Chooses the nonbasic status that fits `rc`, keeping `current` when it already does.
    pub(super) fn place(&self, current: Status, rc: f64, tol: f64) -> Status {
        match (self.lower, self.upper) {
            _ if self.is_fixed => Status::Fixed,
            (Some(_), Some(_)) => {
                let keep = matches!(current, Status::AtLower | Status::AtUpper);
                if keep && rc.abs().total_cmp(&tol).is_le() {
                    current
                } else if rc.total_cmp(&0.0).is_lt() {
                    Status::AtUpper
                } else {
                    Status::AtLower
                }
            }
            (Some(_), None) => Status::AtLower,
            (None, Some(_)) => Status::AtUpper,
            (None, None) => Status::SuperBasic,
        }
    }
}

/// Auxiliary Phase I boxes derived in O(1) from a column's working interval.
#[derive(Clone, Copy, Debug)]
pub(super) struct BoxBounds {
    pub(super) free: f64,
    pub(super) one_sided: f64,
}

impl BoxBounds {
    /// Boxes favoring driving free columns into the basis.
    pub(super) const RECESSION: BoxBounds = BoxBounds {
        free: 1000.0,
        one_sided: 1.0,
    };

    /// Returns the box replacing `interval`.
    pub(super) const fn relax(&self, interval: Interval<i64>) -> ColumnRange {
        let (lower, upper) = match (interval.lower().is_finite(), interval.upper().is_finite()) {
            (true, true) => (0.0, 0.0),
            (true, false) => (0.0, self.one_sided),
            (false, true) => (-self.one_sided, 0.0),
            (false, false) => (-self.free, self.free),
        };
        ColumnRange {
            lower: Some(lower),
            upper: Some(upper),
            is_fixed: interval.is_bounded(),
        }
    }
}
