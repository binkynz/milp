//! Unified shifted integer variable representation shared by MIR and strong-CG separation.

use milp_core::problem::column;

/// Integer variable with exact finite bounds, row coefficient, active bound shift, and LP value.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ShiftedIntVar {
    /// Column identifier in the problem formulation.
    pub(crate) col: column::Id,
    /// Exact finite lower bound, if present.
    pub(crate) lower: Option<i64>,
    /// Exact finite upper bound, if present.
    pub(crate) upper: Option<i64>,
    /// Exact linear coefficient in the current base inequality.
    pub(crate) coeff: i128,
    /// Active shift bound (either lower or upper).
    pub(crate) shift: super::Shift,
    /// Current LP primal value of `col`.
    pub(crate) val: f64,
}

impl ShiftedIntVar {
    /// Builds a [`ShiftedIntVar`] shifted to whichever finite bound is nearer `val`.
    pub(crate) fn new(
        col: column::Id,
        lower: Option<i64>,
        upper: Option<i64>,
        coeff: i128,
        val: f64,
    ) -> Option<Self> {
        let shift = match (lower, upper) {
            (Some(lo), Some(hi)) => super::Shift::nearer(lo, hi, val),
            (Some(lo), None) => super::Shift::Lower(lo),
            (None, Some(hi)) => super::Shift::Upper(hi),
            (None, None) => return None,
        };

        Some(Self {
            col,
            lower,
            upper,
            coeff,
            shift,
            val,
        })
    }

    /// Returns `true` when both finite lower and upper bounds exist.
    pub(crate) const fn complementable(&self) -> bool {
        self.lower.is_some() && self.upper.is_some()
    }

    /// Returns `true` when `val` lies strictly inside all finite bounds beyond `tol`.
    pub(crate) fn interior(&self, tol: f64) -> bool {
        match (self.lower, self.upper) {
            (Some(lo), Some(hi)) => self.val > (lo as f64) + tol && self.val < (hi as f64) - tol,
            (Some(lo), None) => self.val > (lo as f64) + tol,
            (None, Some(hi)) => self.val < (hi as f64) - tol,
            (None, None) => false,
        }
    }

    /// Coefficient of the nonnegative slack that replaces `col` under the active shift.
    pub(crate) const fn shifted_coeff(&self) -> Option<i128> {
        match self.shift {
            super::Shift::Lower(_) => Some(self.coeff),
            super::Shift::Upper(_) => self.coeff.checked_neg(),
        }
    }

    /// Nonnegative LP distance from the active shift bound.
    pub(crate) fn distance(&self) -> f64 {
        match self.shift {
            super::Shift::Lower(lo) => (self.val - (lo as f64)).max(0.0),
            super::Shift::Upper(hi) => ((hi as f64) - self.val).max(0.0),
        }
    }

    /// Finite interval span `upper - lower` when both bounds exist and span is positive.
    pub(crate) fn range(&self) -> Option<f64> {
        let lo = self.lower?;
        let hi = self.upper?;
        let span = i128::from(hi) - i128::from(lo);
        (span > 0).then_some(span as f64)
    }

    /// Returns a copy shifted to the opposite finite bound, if available.
    pub(crate) fn complemented(self) -> Option<Self> {
        let shift = match self.shift {
            super::Shift::Lower(_) => super::Shift::Upper(self.upper?),
            super::Shift::Upper(_) => super::Shift::Lower(self.lower?),
        };
        Some(Self { shift, ..self })
    }
}
