//! Exact `i128` fast-path and common-denominator `BigInt` primal and dual verification.
//!
//! Unifies exact primal feasibility checking, dual multiplier and reduced-cost sign checks,
//! exact dual-bound evaluation, and rational linear row validation using a shared `GcdScratch`
//! buffer to amortize denominator reductions.

pub(crate) mod dual;
pub(crate) mod primal;
#[cfg(test)]
mod tests;
pub(crate) mod unscale;

use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::domain;
use milp_exact::{number, rational};
use milp_simplex::session::snapshot as simplex_snapshot;

pub use self::dual::{dual_row_sign_ok, rc_sign_ok, verify_duals, verify_duals_and_bound};
pub use self::primal::{verify_linear_row_rational, verify_primals};

/// Outcome of an `i128` fast-path feasibility check before falling back to `BigInt`.
enum FastCheck<T> {
    Verified(T),
    Rejected,
    Overflow,
}

/// Controls whether exact dual multiplier and reduced-cost rationals are materialized.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NeedDuals {
    /// Verify dual feasibility and materialize exact dual and reduced-cost rationals.
    Yes,
    /// Verify dual feasibility without allocating output rational vectors.
    ScaledOnly,
}

/// Controls whether nonbasic variables on open/steered sides may take finite stand-in values.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SteeringMode {
    /// Require unsteered exact bounds (doubly free nonbasics take `0`).
    ExactOnly,
    /// Allow simplex steering stand-in values on open sides.
    AllowSteered,
}

/// Sign classification used by exact dual and reduced-cost feasibility checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SignClass {
    /// Exactly zero.
    Zero,
    /// Strictly positive.
    Positive,
    /// Strictly negative.
    Negative,
}

impl SignClass {
    /// Classifies an `i128` value by sign.
    #[must_use]
    pub const fn of_i128(v: i128) -> Self {
        if v == 0 {
            Self::Zero
        } else if v > 0 {
            Self::Positive
        } else {
            Self::Negative
        }
    }

    /// Classifies a [`num_bigint::BigInt`] value by sign.
    #[must_use]
    pub fn of_big(v: &num_bigint::BigInt) -> Self {
        if v.is_zero() {
            Self::Zero
        } else if v.is_positive() {
            Self::Positive
        } else {
            Self::Negative
        }
    }
}

/// Whether one side of a column or row box is finitely bounded or open/steered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SideFreedom {
    /// Side carries an owned finite bound.
    Bounded,
    /// Side is open or represented by a simplex steering stand-in.
    Free,
}

impl SideFreedom {
    /// Constructs a [`SideFreedom`] from a boolean flag (`true` => [`Self::Free`]).
    #[must_use]
    pub const fn from_free(is_free: bool) -> Self {
        if is_free { Self::Free } else { Self::Bounded }
    }

    /// Returns `true` when this side is open/steered.
    #[must_use]
    pub const fn is_free(self) -> bool {
        matches!(self, Self::Free)
    }
}

/// Active scaled-space column bounds and open-side flags for exact verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveCol {
    /// Active lower bound in scaled coordinates.
    pub lower: i64,
    /// Active upper bound in scaled coordinates.
    pub upper: i64,
    /// Lower-side freedom state.
    pub free_lower: SideFreedom,
    /// Upper-side freedom state.
    pub free_upper: SideFreedom,
}

/// Borrowed active scaled-space row descriptor for exact verification.
#[derive(Clone, Copy, Debug)]
pub struct RowInfo<'a> {
    /// Row `(column_slot, coeff)` pairs in scaled coordinates.
    pub terms: &'a [(usize, i64)],
    /// Declared scaled constraint range, or `None` for a tautological empty row.
    pub range: Option<domain::Range>,
    /// Active row activity lower bound.
    pub box_lower: i64,
    /// Active row activity upper bound.
    pub box_upper: i64,
    /// Lower-side freedom state.
    pub free_lower: SideFreedom,
    /// Upper-side freedom state.
    pub free_upper: SideFreedom,
}

/// Immutable evaluation context for exact primal and dual verification of a basis iterate.
pub struct EvalContext<'a> {
    /// Active scaled-space columns.
    pub cols: &'a [ActiveCol],
    /// Active scaled-space rows.
    pub rows: &'a [RowInfo<'a>],
    /// Minimization objective coefficients indexed by column slot.
    pub costs_min: &'a [i64],
    /// Constant minimization objective offset (used by [`verify_duals_and_bound`]).
    pub offset_min: i128,
    /// Column simplex basis statuses.
    pub col_statuses: &'a [simplex_snapshot::Status],
    /// Row simplex basis statuses.
    pub row_statuses: &'a [simplex_snapshot::Status],
    /// Maps column slot to basic position index, or `u32::MAX` for nonbasic columns.
    pub col_to_basic: &'a [u32],
    /// Row indices of nonbasic rows in basis system order.
    pub nonbasic_rows: &'a [u32],
    /// Whether to materialize dual and reduced-cost rational vectors.
    pub need_duals: NeedDuals,
}

/// Result of exact primal feasibility verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrimalCheck {
    /// Materialized exact scaled primals and minimization objective.
    Exact {
        /// Exact scaled primal values in column order.
        scaled_primals: Vec<number::Rational>,
        /// Exact minimization objective in scaled coordinates.
        objective_min: number::Rational,
    },
    /// Common-denominator scaled integer numerators (avoids per-entry GCD until needed).
    Scaled {
        /// Numerators corresponding to `common_den`.
        primal_nums: Vec<num_bigint::BigInt>,
        /// Objective numerator corresponding to `common_den`.
        objective_min_num: num_bigint::BigInt,
        /// Strictly positive shared denominator.
        common_den: num_bigint::BigInt,
    },
}

impl PrimalCheck {
    /// Materializes the scaled primals and minimization objective.
    pub(crate) fn into_big_rationals(
        self,
    ) -> (Vec<num_rational::BigRational>, num_rational::BigRational) {
        match self {
            Self::Exact {
                scaled_primals,
                objective_min,
            } => (
                scaled_primals
                    .into_iter()
                    .map(number::Rational::into_big_rational)
                    .collect(),
                objective_min.into_big_rational(),
            ),
            Self::Scaled {
                primal_nums,
                objective_min_num,
                common_den,
            } => (
                primal_nums
                    .into_iter()
                    .map(|num| num_rational::BigRational::new(num, common_den.clone()))
                    .collect(),
                num_rational::BigRational::new(objective_min_num, common_den),
            ),
        }
    }
}

/// Result of exact dual feasibility verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DualCheck {
    /// Materialized exact unperturbed dual multipliers and reduced costs in scaled coordinates.
    Exact {
        /// Exact scaled dual multipliers indexed by row slot.
        duals_min: Vec<number::Rational>,
        /// Exact scaled reduced costs indexed by column slot.
        reduced_costs_min: Vec<number::Rational>,
    },
    /// Dual feasibility verified without materializing output vectors.
    VerifiedOnly,
}

/// Builds a [`RowInfo`] from row terms, optional range, and active column boxes.
#[must_use]
pub(crate) fn make_row_info<'a>(
    terms: &'a [(usize, i64)],
    range: Option<domain::Range>,
    cols: &[ActiveCol],
) -> Option<RowInfo<'a>> {
    let Some(range) = range else {
        return Some(RowInfo {
            terms,
            range: None,
            box_lower: 0,
            box_upper: 0,
            free_lower: SideFreedom::Free,
            free_upper: SideFreedom::Free,
        });
    };

    let mut low = 0_i128;
    let mut high = 0_i128;
    let (mut st_lo, mut st_hi) = (false, false);
    for &(c_idx, coeff) in terms {
        let col = cols.get(c_idx)?;
        if coeff == 0 {
            continue;
        }
        let at_lo = i128::from(coeff).checked_mul(i128::from(col.lower))?;
        let at_hi = i128::from(coeff).checked_mul(i128::from(col.upper))?;
        low = low.saturating_add(at_lo.min(at_hi));
        high = high.saturating_add(at_lo.max(at_hi));
        let (to_lo, to_hi) = if coeff < 0 {
            (col.free_upper.is_free(), col.free_lower.is_free())
        } else {
            (col.free_lower.is_free(), col.free_upper.is_free())
        };
        st_lo |= to_lo;
        st_hi |= to_hi;
    }

    let limit = i128::from(domain::BOUND_LIMIT);
    let sides_lo = st_lo || low < -limit;
    let sides_hi = st_hi || high > limit;
    let (own_lo, own_hi) = range.bounds();
    let req_lo = own_lo.map_or(low, i128::from);
    let req_hi = own_hi.map_or(high, i128::from);
    let mut lower = req_lo.max(low);
    let mut upper = req_hi.min(high);
    if lower > upper && req_lo > high && st_hi {
        upper = lower;
    } else if lower > upper && req_hi < low && st_lo {
        lower = upper;
    }
    let free_lower = sides_lo && own_lo.is_none_or(|own| i128::from(own) < low);
    let free_upper = sides_hi && own_hi.is_none_or(|own| i128::from(own) > high);
    let clamp_i64 = |side: i128, is_free: bool| -> Option<i64> {
        let clamped = if is_free {
            side.clamp(-limit, limit)
        } else {
            side
        };
        i64::try_from(clamped).ok()
    };

    Some(RowInfo {
        terms,
        range: Some(range),
        box_lower: clamp_i64(lower, free_lower)?,
        box_upper: clamp_i64(upper, free_upper)?,
        free_lower: SideFreedom::from_free(free_lower),
        free_upper: SideFreedom::from_free(free_upper),
    })
}

/// Assigns nonbasic column values for all columns in `cols` under `steering`.
#[must_use]
pub(crate) fn collect_nonbasic_vals(
    cols: &[ActiveCol],
    col_statuses: &[simplex_snapshot::Status],
    steering: SteeringMode,
) -> Option<Vec<i64>> {
    if cols.len() != col_statuses.len() {
        return None;
    }
    cols.iter()
        .zip(col_statuses)
        .map(|(col, &status)| assign_nonbasic_i64(col, status, steering))
        .collect()
}

/// Returns the fixed `i64` coordinate for a single column under its simplex basis status.
#[must_use]
pub(crate) fn assign_nonbasic_i64(
    col: &ActiveCol,
    status: simplex_snapshot::Status,
    steering: SteeringMode,
) -> Option<i64> {
    let allow_steering = steering == SteeringMode::AllowSteered;
    match status {
        simplex_snapshot::Status::Basic => Some(0),
        simplex_snapshot::Status::Lower => {
            if col.free_lower.is_free() && !allow_steering {
                col.free_upper.is_free().then_some(0)
            } else {
                Some(col.lower)
            }
        }
        simplex_snapshot::Status::Upper => {
            if col.free_upper.is_free() && !allow_steering {
                col.free_lower.is_free().then_some(0)
            } else {
                Some(col.upper)
            }
        }
    }
}

/// Returns the active bound side value of a nonbasic row, or `None` if `status` is `Basic`.
#[must_use]
pub(crate) const fn nonbasic_row_side(
    row: &RowInfo<'_>,
    status: simplex_snapshot::Status,
) -> Option<i64> {
    match status {
        simplex_snapshot::Status::Basic => None,
        simplex_snapshot::Status::Lower => Some(row.box_lower),
        simplex_snapshot::Status::Upper => Some(row.box_upper),
    }
}

/// Whether a multiplier of sign `sign` on a row boxed by `sides` prices a side `range` declares,
/// rather than an activity limit implied by the column bounds.
#[must_use]
pub(crate) fn is_declared_side(range: domain::Range, sides: (i64, i64), sign: SignClass) -> bool {
    let (own_lower, own_upper) = range.bounds();
    match sign {
        SignClass::Zero => true,
        SignClass::Positive => own_lower == Some(sides.0),
        SignClass::Negative => own_upper == Some(sides.1),
    }
}

/// Accumulates `x * coeff` into `acc` without allocating a temporary `BigInt` for `0`, `1`, or `-1`.
#[inline]
pub(super) fn add_mul_i64(acc: &mut num_bigint::BigInt, x: &num_bigint::BigInt, coeff: i64) {
    match coeff {
        0 => {}
        1 => *acc += x,
        -1 => *acc -= x,
        _ => *acc += x * coeff,
    }
}

/// Negates `nums` and `den` when `den < 0` so the shared denominator becomes non-negative.
pub fn normalize_positive_den(nums: &mut [num_bigint::BigInt], den: &mut num_bigint::BigInt) {
    if den.is_negative() {
        *den = -&*den;
        for num in nums {
            *num = -&*num;
        }
    }
}

/// Converts a verified `(num, den)` `i128` pair to a canonical [`number::Rational`], returning
/// `None` when `den == 0`.
#[must_use]
pub fn rational_from_i128_pair(num: i128, den: i128) -> Option<number::Rational> {
    if den == 0 {
        return None;
    }
    if num == 0 {
        return Some(number::Rational::zero());
    }
    if num == den {
        return Some(number::Rational::one());
    }
    number::Rational::new(num, den).ok()
}

/// Converts a `(num, den)` [`num_bigint::BigInt`] pair to a canonical [`number::Rational`],
/// returning `None` when `den == 0`.
#[must_use]
pub fn rational_from_big_pair(
    num: &num_bigint::BigInt,
    den: &num_bigint::BigInt,
) -> Option<number::Rational> {
    let mut scratch = rational::GcdScratch::new();
    rational_from_big_pair_with_scratch(num, den, &mut scratch)
}

/// Converts a `(num, den)` [`num_bigint::BigInt`] pair using a reusable [`rational::GcdScratch`],
/// returning `None` when `den == 0`.
#[must_use]
pub(crate) fn rational_from_big_pair_with_scratch(
    num: &num_bigint::BigInt,
    den: &num_bigint::BigInt,
    scratch: &mut rational::GcdScratch,
) -> Option<number::Rational> {
    if den.is_zero() {
        return None;
    }
    if num.is_zero() {
        return Some(number::Rational::zero());
    }
    if num == den {
        return Some(number::Rational::one());
    }
    if let (Some(n), Some(d)) = (num.to_i128(), den.to_i128())
        && d != 0
    {
        return rational_from_i128_pair(n, d);
    }

    number::Rational::from_bigint_parts_with_scratch(num.clone(), den.clone(), scratch).ok()
}

/// Converts an owned `num` and borrowed `den` using a reusable [`rational::GcdScratch`],
/// returning `None` when `den == 0`.
#[must_use]
pub(crate) fn rational_from_owned_big_pair_with_scratch(
    num: num_bigint::BigInt,
    den: &num_bigint::BigInt,
    scratch: &mut rational::GcdScratch,
) -> Option<number::Rational> {
    if den.is_zero() {
        return None;
    }
    if num.is_zero() {
        return Some(number::Rational::zero());
    }
    if &num == den {
        return Some(number::Rational::one());
    }
    if let (Some(n), Some(d)) = (num.to_i128(), den.to_i128())
        && d != 0
    {
        return rational_from_i128_pair(n, d);
    }

    number::Rational::from_bigint_parts_with_scratch(num, den.clone(), scratch).ok()
}
