//! Methodized transposed pivot-row pricing (`rho^T [A, -I]`), scale-aware tolerances,
//! cancellation speck filtering, nonbasic placement, and conservative Lagrangian lower bounds.

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::LpRow;
use milp_core::domain::BoundSide;
use milp_core::sparse::Scattered;
use milp_core::units::{FiniteF64, PositiveFiniteF64, Sign};
use milp_core::util::{f64_max, f64_min, i64_to_f64, usize_to_u64};
use milp_exact::dyadic::mul_pow2;

use crate::basis::{NonbasicStatus, Partition};
use crate::error::{Error, Stage};
use crate::lp::{Col, ColumnKind, ScaledLp, ScaledRange, SignedScaleExp};
use crate::simplex::Iterate;

/// Validated nonzero finite `f64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub(crate) struct NonZeroFiniteF64(FiniteF64);

impl NonZeroFiniteF64 {
    /// Validates that `value` is finite and nonzero.
    /// # Errors
    /// Returns [`Error::NumericalFailure`] if `value` is `0.0`, `-0.0`, `NaN`, or infinite.
    pub(crate) fn new(value: f64) -> Result<Self, Error> {
        let finite = FiniteF64::new(value).map_err(|_| Error::NumericalFailure {
            stage: Stage::Solve,
        })?;
        if finite.get() == 0.0 {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        Ok(Self(finite))
    }

    /// Returns the strictly positive absolute magnitude.
    #[inline]
    #[must_use]
    pub(crate) fn abs(self) -> PositiveFiniteF64 {
        PositiveFiniteF64::new(self.0.get().abs()).unwrap_or(milp_core::positive_finite_f64!(1.0))
    }

    /// Returns the sign of the value.
    #[inline]
    #[must_use]
    pub(crate) fn sign(self) -> Sign {
        Sign::from_bool(self.0.get().total_cmp(&0.0).is_gt())
    }
}

/// Validated BFRT nonbasic bound flip recorded during the dual ratio test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BoundFlip {
    col: Col,
    target: BoundSide,
    width: PositiveFiniteF64,
}

impl BoundFlip {
    /// Constructs a validated bound flip.
    #[must_use]
    pub(crate) const fn new(col: Col, target: BoundSide, width: PositiveFiniteF64) -> Self {
        Self { col, target, width }
    }

    /// Nonbasic column flipping between bounds.
    #[inline]
    #[must_use]
    pub(crate) const fn col(self) -> Col {
        self.col
    }

    /// Signed primal displacement (`+width` to upper, `-width` to lower).
    #[inline]
    #[must_use]
    pub(crate) const fn signed_delta(self) -> f64 {
        match self.target {
            BoundSide::Upper => self.width.get(),
            BoundSide::Lower => -self.width.get(),
        }
    }

    /// Resting nonbasic status corresponding to `self.target`.
    #[inline]
    #[must_use]
    pub(crate) const fn next_status(self) -> NonbasicStatus {
        match self.target {
            BoundSide::Lower => NonbasicStatus::AtLower,
            BoundSide::Upper => NonbasicStatus::AtUpper,
        }
    }
}

/// Active phase of primal simplex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrimalPhase {
    /// Minimizing the piecewise-linear sum of bound infeasibilities.
    PhaseOne,
    /// Optimizing the real objective over a primal-feasible basis.
    PhaseTwo,
}

impl PrimalPhase {
    /// Returns `true` during Phase I.
    #[must_use]
    pub(crate) const fn is_phase_one(self) -> bool {
        matches!(self, Self::PhaseOne)
    }
}

/// Active anti-cycling pricing mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PricingRule {
    Weighted,
    Bland,
}

/// Dirty-index threshold numerator (`3 * changed >= row_count` triggers a full rescan).
const DIRTY_RESCAN_NUMERATOR: usize = 3;

/// Relative error limit and strict sign agreement required between `FTRAN` and `BTRAN` pivots.
const PIVOT_AGREEMENT_TOL: f64 = 1e-7;

/// Relative roundoff allowance on row/bound tolerances proportional to `|bound|`.
const BOUND_ROUNDOFF: f64 = 1e-12;

/// Pure scale-aware tolerance and numerical-agreement helpers for simplex hot loops.
pub(super) struct Tolerances;

impl Tolerances {
    /// Returns the effective primal feasibility tolerance scaled by `|bound|`.
    #[must_use]
    pub(super) fn primal_at(base_tol: f64, bound: f64) -> f64 {
        base_tol + BOUND_ROUNDOFF * bound.abs()
    }

    /// Returns the effective dual feasibility tolerance scaled by `1 + |cost|`.
    #[must_use]
    pub(super) fn dual_at(base_tol: f64, cost: f64) -> f64 {
        base_tol * (1.0 + cost.abs())
    }

    /// Returns `true` when `changed * 3 >= row_count` so a full rescan beats incremental updates.
    #[must_use]
    pub(super) const fn should_full_rescan(changed: usize, row_count: usize) -> bool {
        changed.saturating_mul(DIRTY_RESCAN_NUMERATOR) >= row_count
    }

    /// Checks whether two computations of a pivot element are finite, share strict sign, and
    /// agree within `1e-7` relative error.
    #[must_use]
    pub(super) fn pivots_agree(a: f64, b: f64) -> bool {
        if !a.is_finite() || !b.is_finite() {
            return false;
        }
        if (a * b).total_cmp(&0.0).is_le() {
            return false;
        }
        let scale = f64_max(a.abs(), b.abs());
        (a - b)
            .abs()
            .total_cmp(&(PIVOT_AGREEMENT_TOL * scale))
            .is_le()
    }
}

impl ScaledLp {
    /// Computes `out = rho^T [A, -I]` reusing [`ScaledLp::accumulate_row_transpose`] and charging
    /// scan operations to `control`.
    pub(crate) fn price_row_transpose(
        &self,
        rho: &Scattered<LpRow, f64>,
        out: &mut Scattered<Col, f64>,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let visited = self.accumulate_row_transpose(rho, out, |_| false)?;
        let _ = control.record(CounterFamily::Scan, Ops::new(usize_to_u64(visited.max(1))));
        Ok(())
    }

    /// Distinguishes genuine pivot-row entries from cancellation roundoff specks via a
    /// column-local magnitude test (`|rho^T A_j| > zero_tol * sum(|rho_r * A_{r,j}|)`).
    #[must_use]
    pub(super) fn is_genuine_row_entry(
        &self,
        rho: &Scattered<LpRow, f64>,
        col: Col,
        abs_oriented: f64,
        zero_tol: f64,
    ) -> bool {
        let Some(kind) = col.classify(self.var_count(), self.row_count()) else {
            return false;
        };
        let lp_col = match kind {
            ColumnKind::Logical(_) => return true,
            ColumnKind::Structural(c) => c,
        };
        let Some((rows, vals)) = self.col(lp_col) else {
            return false;
        };
        let mut sum_abs = 0.0_f64;
        for (&row, &val) in rows.iter().zip(vals) {
            if let Some(mult) = rho.get(row) {
                sum_abs += (mult * val).abs();
            }
        }
        sum_abs.is_finite()
            && sum_abs.total_cmp(&0.0).is_gt()
            && abs_oriented.total_cmp(&(zero_tol * sum_abs)).is_gt()
    }
}

impl ScaledRange {
    /// Finite resting value for a nonbasic column under `self` (free/superbasic rest at `0.0`).
    /// # Errors
    /// Returns [`Error::NumericalFailure`] when `status` demands an unbounded endpoint.
    pub(crate) fn resting_value(self, status: NonbasicStatus) -> Result<f64, Error> {
        let val = match status {
            NonbasicStatus::AtLower | NonbasicStatus::Fixed => {
                self.is_lower_finite().then(|| self.lower())
            }
            NonbasicStatus::AtUpper => self.is_upper_finite().then(|| self.upper()),
            NonbasicStatus::Free | NonbasicStatus::SuperBasic => Some(0.0),
        };
        val.ok_or(Error::NumericalFailure {
            stage: Stage::Solve,
        })
    }

    /// Chooses a dual-feasible nonbasic status matching `rc`, preserving `current` when already
    /// valid.
    #[must_use]
    pub(super) fn place_nonbasic_status(
        self,
        current: Option<NonbasicStatus>,
        rc: f64,
        tol: f64,
    ) -> NonbasicStatus {
        match (self.is_lower_finite(), self.is_upper_finite()) {
            _ if self.is_fixed() => NonbasicStatus::Fixed,
            (true, true) => match current {
                Some(nb @ (NonbasicStatus::AtLower | NonbasicStatus::AtUpper))
                    if rc.abs().total_cmp(&tol).is_le() =>
                {
                    nb
                }
                _ if rc.total_cmp(&0.0).is_lt() => NonbasicStatus::AtUpper,
                _ => NonbasicStatus::AtLower,
            },
            (true, false) => NonbasicStatus::AtLower,
            (false, true) => NonbasicStatus::AtUpper,
            (false, false) => NonbasicStatus::Free,
        }
    }
}

impl Iterate {
    /// Converts a scaled Lagrangian lower bound to a conservative unscaled lower bound,
    /// subtracting a rounding margin covering both `min_obj_offset` conversion and addition.
    #[must_use]
    pub(super) fn unscale_safe_min_lower_bound(
        lb: f64,
        cost_exp: SignedScaleExp,
        min_obj_offset: i64,
    ) -> Option<f64> {
        let scaled = mul_pow2(lb, -i32::from(cost_exp.get()));
        let offset = i64_to_f64(min_obj_offset);
        let safe = (scaled + offset) - BOUND_ROUNDOFF * (offset.abs() + scaled.abs());
        safe.is_finite().then_some(safe)
    }

    /// Conservative Lagrangian lower bound for cutoff checks when dual-feasible.
    ///
    /// Returns `None` if basic dual residuals exceed `dual_tol`, if any variable has a
    /// sign-violating reduced cost (including cancellation error) on an unbounded side,
    /// or if any term is non-finite.
    #[must_use]
    pub(super) fn safe_dual_lower_bound(
        &self,
        lp: &ScaledLp,
        partition: &Partition,
        dual_tol: f64,
    ) -> Option<f64> {
        let Ok(dual_res) = self.max_dual_residual(lp, partition) else {
            return None;
        };
        if dual_res.get().total_cmp(&dual_tol).is_gt() {
            return None;
        }
        let var_count = lp.var_count();
        let row_count = lp.row_count();
        let mut lb = 0.0_f64;
        let mut mag_sum = 1.0_f64;
        for (col, &status) in partition.col_status().iter() {
            let range = lp.col_bounds(col)?;
            let (rc, abs_sum, nnz) = match col.classify(var_count, row_count)? {
                ColumnKind::Structural(lp_col) => {
                    let cost = lp.min_cost(col)?;
                    let (rows, vals) = lp.col(lp_col)?;
                    let mut val = cost;
                    let mut sum = cost.abs();
                    for (&row, &a) in rows.iter().zip(vals) {
                        let prod = a * self.dual_val(row)?;
                        val -= prod;
                        sum += prod.abs();
                    }
                    let rc = if status.is_basic() {
                        val
                    } else {
                        self.rc_val(col)?
                    };
                    (rc, f64_max(sum, rc.abs()), rows.len())
                }
                ColumnKind::Logical(row) => {
                    let y = self.dual_val(row)?;
                    let rc = if status.is_basic() {
                        y
                    } else {
                        self.rc_val(col)?
                    };
                    (rc, f64_max(y.abs(), rc.abs()), 1)
                }
            };
            if !rc.is_finite() || !abs_sum.is_finite() {
                return None;
            }
            let factor = f64_max(
                1e-12,
                f64::from(u32::try_from(nnz.saturating_add(2)).ok()?) * f64::EPSILON,
            );
            let rc_err = factor * abs_sum;
            if rc == 0.0 && rc_err == 0.0 {
                continue;
            }
            let r_lo = rc - rc_err;
            let r_hi = rc + rc_err;
            if !(r_lo.is_finite() && r_hi.is_finite()) {
                return None;
            }
            let (term, abs_term) = if range.is_fixed() {
                let bound = range.lower();
                let (c0, c1) = (r_lo * bound, r_hi * bound);
                (f64_min(c0, c1), f64_max(c0.abs(), c1.abs()))
            } else if range.is_lower_finite() && range.is_upper_finite() {
                let (lo, hi) = (range.lower(), range.upper());
                let (c0, c1, c2, c3) = (r_lo * lo, r_lo * hi, r_hi * lo, r_hi * hi);
                (
                    f64_min(f64_min(c0, c1), f64_min(c2, c3)),
                    f64_max(f64_max(c0.abs(), c1.abs()), f64_max(c2.abs(), c3.abs())),
                )
            } else if range.is_lower_finite() {
                if r_lo.total_cmp(&0.0).is_le() {
                    return None;
                }
                let lo = range.lower();
                let (c0, c1) = (r_lo * lo, r_hi * lo);
                (f64_min(c0, c1), f64_max(c0.abs(), c1.abs()))
            } else if range.is_upper_finite() {
                if r_hi.total_cmp(&0.0).is_ge() {
                    return None;
                }
                let hi = range.upper();
                let (c0, c1) = (r_lo * hi, r_hi * hi);
                (f64_min(c0, c1), f64_max(c0.abs(), c1.abs()))
            } else {
                return None;
            };
            if !(term.is_finite() && abs_term.is_finite()) {
                return None;
            }
            lb += term;
            mag_sum += abs_term;
        }
        let safe = lb - 1e-10 * mag_sum;
        safe.is_finite().then_some(safe)
    }
}
