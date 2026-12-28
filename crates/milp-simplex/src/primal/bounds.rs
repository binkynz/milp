//! Scaled floating-point working bounds, optionally perturbed against degeneracy.

use milp_core::domain::BoundSide;
use milp_core::index::IndexVec;

use crate::basis::SimplexCore;
use crate::error::Error;
use crate::slot::{self, Col};

/// Scaled column bounds used by the ratio test, with unbounded sides at infinity.
#[derive(Clone, Debug, Default)]
pub(super) struct WorkBounds {
    lower: IndexVec<Col, f64>,
    upper: IndexVec<Col, f64>,
    /// Some bounds were widened by a perturbation round.
    is_perturbed: bool,
    /// Some bound was moved to meet a leaving column.
    has_shift: bool,
}

impl WorkBounds {
    /// Loads the exact working bounds of `core.state()`, dropping any
    /// perturbation or shift.
    pub(super) fn load(&mut self, core: &SimplexCore) -> Result<(), Error> {
        self.lower.clear();
        self.upper.clear();
        self.is_perturbed = false;
        self.has_shift = false;
        for col_idx in 0..core.state().col_count() {
            let col = slot::key_from_usize::<Col>("primal.cols", col_idx)?;
            let (lower, upper) = core.state().scaled_col_bounds(col, core.scaling())?;
            let _ = self.lower.push(lower.unwrap_or(f64::NEG_INFINITY))?;
            let _ = self.upper.push(upper.unwrap_or(f64::INFINITY))?;
        }
        Ok(())
    }

    /// Returns `true` while a perturbation round is active.
    pub(super) const fn is_perturbed(&self) -> bool {
        self.is_perturbed
    }

    /// Returns `true` when some bound differs from its exact working value.
    pub(super) const fn is_modified(&self) -> bool {
        self.is_perturbed || self.has_shift
    }

    /// Returns the bound of `col` on `side`.
    pub(super) fn endpoint(&self, col: Col, side: BoundSide) -> Result<f64, Error> {
        let table = match side {
            BoundSide::Lower => &self.lower,
            BoundSide::Upper => &self.upper,
        };
        table.get(col).copied().ok_or(Error::DimensionMismatch)
    }

    /// Returns `-1.0` when `x` lies below the lower bound by more than `tol`, `1.0` when
    /// above the upper bound, and `0.0` otherwise.
    pub(super) fn violation_sign(&self, col: Col, x: f64, tol: f64) -> Result<f64, Error> {
        let below = self.endpoint(col, BoundSide::Lower)? - x;
        let above = x - self.endpoint(col, BoundSide::Upper)?;
        Ok(if below.total_cmp(&tol).is_gt() {
            -1.0
        } else if above.total_cmp(&tol).is_gt() {
            1.0
        } else {
            0.0
        })
    }

    /// Returns `true` when `x` is finite and strictly between the bounds of `col`.
    pub(super) fn is_interior(&self, col: Col, x: f64) -> Result<bool, Error> {
        let lower = self.endpoint(col, BoundSide::Lower)?;
        let upper = self.endpoint(col, BoundSide::Upper)?;
        Ok(x.is_finite() && lower.total_cmp(&x).is_lt() && x.total_cmp(&upper).is_lt())
    }

    /// Relaxes the finite bounds of `col`, each relative to its own magnitude.
    pub(super) fn widen(&mut self, col: Col, below: f64, above: f64) -> Result<(), Error> {
        let lower = self.lower.get_mut(col).ok_or(Error::DimensionMismatch)?;
        if lower.is_finite() {
            *lower -= below * milp_core::util::f64_max(lower.abs(), 1.0);
        }
        let upper = self.upper.get_mut(col).ok_or(Error::DimensionMismatch)?;
        if upper.is_finite() {
            *upper += above * milp_core::util::f64_max(upper.abs(), 1.0);
        }
        self.is_perturbed = true;
        Ok(())
    }

    /// Moves the bound of `col` on `side` out to `value`.
    pub(super) fn shift(&mut self, col: Col, side: BoundSide, value: f64) -> Result<(), Error> {
        let table = match side {
            BoundSide::Lower => &mut self.lower,
            BoundSide::Upper => &mut self.upper,
        };
        *table.get_mut(col).ok_or(Error::DimensionMismatch)? = value;
        self.has_shift = true;
        Ok(())
    }
}
