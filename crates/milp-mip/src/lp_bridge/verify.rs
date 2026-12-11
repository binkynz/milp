//! Clock-isolated exact dual, Farkas, primal-dual, and rational candidate
//! verification helpers enforcing `SteeringOnly` vs. `safe_direct()` contracts.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::column;
use milp_exact::{number, rational, value};
use milp_simplex::session::basis as simplex_basis;
use milp_simplex::{bound, cert, model as simplex_model, session as simplex_session, solve};

use crate::kernel::model;
use crate::policy;

/// Errors raised when an exact verification check detects corruption or failure.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum VerifyError {
    /// Simplex certificate confirmation failed against current session trail/version.
    #[error("simplex certificate binding confirmation failed: {error}")]
    ConfirmationFailed {
        /// Underlying confirmation mismatch.
        #[from]
        error: cert::ConfirmationError,
    },
    /// Simplex invariant check returned an internal verification failure.
    #[error("simplex invariant verification failed during safe bound reconstruction")]
    SimplexInvariant,
    /// Verified Farkas certificate did not confirm dual infeasibility.
    #[error("Farkas certificate failed exact verification check")]
    FarkasRejected,
    /// Verified primal-dual certificate failed exact verification check.
    #[error("primal-dual certificate failed exact verification check")]
    PrimalDualRejected,
    /// Rational candidate violated model bounds or a linear constraint.
    #[error("rational primal candidate failed exact linear constraint check")]
    RationalCandidateInvalid,
}

/// Extracted bound and optional exact primal-dual certification summary.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedBounds {
    /// Exact safe dual bound reconstructed per [`policy::BoundEvalMode`].
    pub safe_bound: Option<bound::Safe>,
    /// Extracted owned primal-dual certificate awaiting session confirmation, if requested.
    pub primal_dual: Option<cert::PrimalDual>,
}

/// Exact anchored reduced cost extracted from an optimal simplex solve.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawReducedCost {
    /// Canonical MIP column slot.
    pub column: column::Id,
    /// Nonbasic anchored domain side (`Lower` when `rc > 0`, `Upper` when `rc < 0`).
    pub anchor_side: domain::Side,
    /// Active simplex session lower bound at optimum.
    pub session_lower: i64,
    /// Active simplex session upper bound at optimum.
    pub session_upper: i64,
    /// Exact positive reduced-cost magnitude `|rc|`.
    pub abs_rc: number::Rational,
}

/// Exact safe LP lower bound paired with nonzero nonbasic reduced costs from one dual proof.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawReducedCostBundle {
    /// Exact safe dual lower bound produced by the same dual proof object as `entries`.
    pub lp_bound: value::Value,
    /// Nonzero anchored nonbasic reduced costs.
    pub entries: Vec<RawReducedCost>,
}

/// Extracts exact safe lower bounds paired with nonbasic reduced costs for integer columns
/// inside a [`clock::DummyClockGuard`], returning `Ok(None)` under
/// [`policy::BoundEvalMode::SteeringOnly`] or whenever exact reduced-cost certification cannot
/// certify without free-column correction.
///
/// Caller populates `session_lower`/`session_upper` on each returned entry from the session's
/// active box bounds.
pub fn extract_safe_reduced_costs(
    view: &solve::solution::View<'_>,
    col_map: &[simplex_model::column::Id],
    col_integrality: &[column::Integrality],
    eval_mode: policy::BoundEvalMode,
    clock: &mut clock::DetClock,
) -> Result<Option<RawReducedCostBundle>, VerifyError> {
    if eval_mode == policy::BoundEvalMode::SteeringOnly {
        return Ok(None);
    }

    let guard = clock.enter_dummy();
    let res = (|| -> Result<Option<RawReducedCostBundle>, VerifyError> {
        let Some(lp_bound) = view
            .safe_direct()
            .map_err(|_| VerifyError::SimplexInvariant)?
        else {
            return Ok(None);
        };
        let mut entries = Vec::new();
        for (slot, &sid) in col_map.iter().enumerate() {
            if col_integrality.get(slot).copied() != Some(column::Integrality::Integer) {
                continue;
            }
            let expected_side = match view.status(sid) {
                Some(simplex_basis::Status::Lower) => domain::Side::Lower,
                Some(simplex_basis::Status::Upper) => domain::Side::Upper,
                None | Some(simplex_basis::Status::Basic) => continue,
            };
            let Some(rc) = view
                .safe_reduced_cost(sid)
                .map_err(|_| VerifyError::SimplexInvariant)?
            else {
                continue;
            };
            let rc_val = rc.value();
            let abs_rc = match (expected_side, rc_val.sign()) {
                (domain::Side::Lower, Ordering::Greater) => number::Rational::from_value(rc_val),
                (domain::Side::Upper, Ordering::Less) => match rc_val.negated() {
                    Some(neg) => number::Rational::from_value(neg),
                    None => number::Rational::from_big(
                        -number::Rational::from_value(rc_val).into_big_rational(),
                    ),
                },
                _ => continue,
            };
            let Ok(slot_u32) = u32::try_from(slot) else {
                continue;
            };
            entries.push(RawReducedCost {
                column: column::Id::new(slot_u32),
                anchor_side: expected_side,
                session_lower: 0,
                session_upper: 0,
                abs_rc,
            });
        }
        if entries.is_empty() {
            Ok(None)
        } else {
            Ok(Some(RawReducedCostBundle {
                lp_bound: lp_bound.value(),
                entries,
            }))
        }
    })();
    let _ = guard.finish();

    res
}

/// Extracts exact safe lower bounds from `view` honoring [`policy::BoundEvalMode`]:
///
/// - [`policy::BoundEvalMode::SteeringOnly`] skips exact safe reconstruction completely.
/// - [`policy::BoundEvalMode::Direct`] uses `view.safe_direct()` inside [`clock::DummyClockGuard`]
///   first and falls back to metered `view.safe_with_clock(clock)` when free-column correction or
///   wide widening is needed.
/// - [`policy::BoundEvalMode::Each`] and [`policy::BoundEvalMode::Asked`] extract metered
///   `view.safe_with_clock(clock)` plus owned `view.primal_dual()` inside
///   [`clock::DummyClockGuard`].
pub fn extract_safe_bounds(
    view: &solve::solution::View<'_>,
    eval_mode: policy::BoundEvalMode,
    clock: &mut clock::DetClock,
) -> Result<VerifiedBounds, VerifyError> {
    match eval_mode {
        policy::BoundEvalMode::SteeringOnly => Ok(VerifiedBounds {
            safe_bound: None,
            primal_dual: None,
        }),
        policy::BoundEvalMode::Direct => {
            let guard = clock.enter_dummy();
            let direct = view
                .safe_direct()
                .map_err(|_| VerifyError::SimplexInvariant)?;
            let _ = guard.finish();

            let safe_bound = match direct {
                Some(bound) => Some(bound),
                None => view
                    .safe_with_clock(clock)
                    .map_err(|_| VerifyError::SimplexInvariant)?,
            };

            Ok(VerifiedBounds {
                safe_bound,
                primal_dual: None,
            })
        }
        policy::BoundEvalMode::Each | policy::BoundEvalMode::Asked => {
            let safe_bound = view
                .safe_with_clock(clock)
                .map_err(|_| VerifyError::SimplexInvariant)?;
            let guard = clock.enter_dummy();
            let primal_dual = view
                .primal_dual()
                .map_err(|_| VerifyError::SimplexInvariant)?;
            let _ = guard.finish();

            Ok(VerifiedBounds {
                safe_bound,
                primal_dual,
            })
        }
    }
}

/// Verifies an extracted [`cert::PrimalDual`] certificate against `session`
/// inside [`clock::DummyClockGuard`] so verification never alters search `clock`.
pub fn verify_primal_dual(
    session: &simplex_session::Session,
    cert: &cert::PrimalDual,
    clock: &mut clock::DetClock,
) -> Result<(), VerifyError> {
    let mut guard = clock.enter_dummy();
    let verified = session.verify_primal_dual_with_clock(cert, guard.clock_mut())?;
    let _ = guard.finish();
    if !verified {
        return Err(VerifyError::PrimalDualRejected);
    }

    Ok(())
}

/// Confirms an exact [`cert::Farkas`] infeasibility proof's binding against `session`
/// in `O(1)` in release builds, and additionally re-verifies the matrix proof under
/// `debug_assertions` inside [`clock::DummyClockGuard`] without charging search ticks to `clock`.
pub fn verify_farkas(
    session: &simplex_session::Session,
    farkas: &cert::Farkas,
    clock: &mut clock::DetClock,
) -> Result<bool, VerifyError> {
    #[cfg(debug_assertions)]
    {
        let mut guard = clock.enter_dummy();
        let ok = session.verify_with_clock(farkas, guard.clock_mut())?;
        let _ = guard.finish();
        if !ok {
            return Err(VerifyError::FarkasRejected);
        }

        Ok(true)
    }

    #[cfg(not(debug_assertions))]
    {
        let _ = clock;
        session.confirm(farkas.binding())?;

        Ok(true)
    }
}

/// Independently verifies exact rational assignments `values` against all linear
/// constraints, indicators, and cardinalities in `km` inside [`clock::DummyClockGuard`].
pub fn verify_exact_rational_candidate(
    km: &model::Model,
    values: &[number::Rational],
    clock: &mut clock::DetClock,
) -> Result<(), VerifyError> {
    let mut guard = clock.enter_dummy();
    if values.len() != km.num_cols() {
        let _ = guard.finish();
        return Err(VerifyError::RationalCandidateInvalid);
    }

    let mut integer_vals: Vec<i128> = Vec::with_capacity(values.len());
    let mut common_den = BigInt::one();
    for (col_spec, q) in km.columns().iter().zip(values.iter()) {
        guard
            .clock_mut()
            .record(clock::CounterFamily::Propagation, 1);
        if col_spec.integrality == column::Integrality::Integer {
            if !q.is_integer() {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
            let Some(v) = q.as_i128() else {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            };
            integer_vals.push(v);
        } else if !q.is_zero() && !q.is_integer() {
            if let Some((_, d)) = q.as_ratio_i128() {
                let d_big = BigInt::from(d);
                if !(&common_den % &d_big).is_zero() {
                    common_den = rational::Rational::lcm(&common_den, &d_big);
                }
            } else {
                let r = q.to_big_rational();
                let d = r.denom();
                if !(&common_den % d).is_zero() {
                    common_den = rational::Rational::lcm(&common_den, d);
                }
            }
        }
        if let Some(x_i128) = q.as_i128() {
            if let domain::Endpoint::Finite(lo) = col_spec.lower
                && x_i128 < i128::from(lo)
            {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
            if let domain::Endpoint::Finite(hi) = col_spec.upper
                && x_i128 > i128::from(hi)
            {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
        } else {
            let q_big = q.to_big_rational();
            if let domain::Endpoint::Finite(lo) = col_spec.lower
                && q_big < BigRational::from_integer(BigInt::from(lo))
            {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
            if let domain::Endpoint::Finite(hi) = col_spec.upper
                && q_big > BigRational::from_integer(BigInt::from(hi))
            {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
        }
    }

    let all_int_i128 = integer_vals.len() == values.len();
    if all_int_i128 {
        for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
            let terms = km.linear_terms(row_slot);
            guard.clock_mut().record(
                clock::CounterFamily::Propagation,
                u64::try_from(terms.len().max(1)).unwrap_or(u64::MAX),
            );
            let mut acc = Some(0_i128);
            for term in terms {
                let Some(&v) = integer_vals.get(term.column.slot()) else {
                    let _ = guard.finish();
                    return Err(VerifyError::RationalCandidateInvalid);
                };
                if v != 0 && term.coeff != 0 {
                    acc = acc.and_then(|a| {
                        i128::from(term.coeff)
                            .checked_mul(v)
                            .and_then(|p| a.checked_add(p))
                    });
                    if acc.is_none() {
                        break;
                    }
                }
            }
            let ok = match acc {
                Some(a) => {
                    let (lo, hi) = row_spec.range.bounds();
                    lo.is_none_or(|l| a >= i128::from(l)) && hi.is_none_or(|h| a <= i128::from(h))
                }
                None => {
                    let mut big_acc = BigInt::zero();
                    for term in terms {
                        let Some(&v) = integer_vals.get(term.column.slot()) else {
                            let _ = guard.finish();
                            return Err(VerifyError::RationalCandidateInvalid);
                        };
                        if v != 0 && term.coeff != 0 {
                            big_acc += BigInt::from(term.coeff) * BigInt::from(v);
                        }
                    }
                    let (lo, hi) = row_spec.range.bounds();
                    lo.is_none_or(|l| big_acc >= BigInt::from(l))
                        && hi.is_none_or(|h| big_acc <= BigInt::from(h))
                }
            };
            if !ok {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
        }
    } else {
        let scaled: Vec<BigInt> = values
            .iter()
            .map(|q| {
                if q.is_zero() {
                    BigInt::zero()
                } else if let Some(n) = q.as_i128() {
                    &common_den * n
                } else if let Some((n, d)) = q.as_ratio_i128() {
                    (&common_den / d) * n
                } else {
                    let r = q.to_big_rational();
                    (&common_den / r.denom()) * r.numer()
                }
            })
            .collect();

        for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
            let terms = km.linear_terms(row_slot);
            guard.clock_mut().record(
                clock::CounterFamily::Propagation,
                u64::try_from(terms.len().max(1)).unwrap_or(u64::MAX),
            );
            let mut acc = BigInt::zero();
            for term in terms {
                let Some(sx) = scaled.get(term.column.slot()) else {
                    let _ = guard.finish();
                    return Err(VerifyError::RationalCandidateInvalid);
                };
                if !sx.is_zero() && term.coeff != 0 {
                    acc += sx * term.coeff;
                }
            }
            let (lo, hi) = row_spec.range.bounds();
            if let Some(l) = lo
                && acc < &common_den * l
            {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
            if let Some(h) = hi
                && acc > &common_den * h
            {
                let _ = guard.finish();
                return Err(VerifyError::RationalCandidateInvalid);
            }
        }
    }

    if all_int_i128 && km.check_candidate(&integer_vals) != model::CandidateVerdict::Satisfied {
        let _ = guard.finish();
        return Err(VerifyError::RationalCandidateInvalid);
    }

    let _ = guard.finish();

    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SideFreedom {
    Bounded,
    Free,
}

impl SideFreedom {
    pub(crate) const fn from_free(is_free: bool) -> Self {
        if is_free { Self::Free } else { Self::Bounded }
    }

    pub(crate) const fn is_free(self) -> bool {
        matches!(self, Self::Free)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PolishCol {
    pub(crate) lower: i64,
    pub(crate) upper: i64,
    pub(crate) free_lower: SideFreedom,
    pub(crate) free_upper: SideFreedom,
}

#[derive(Clone, Copy)]
pub(crate) struct PolishRow<'a> {
    pub(crate) terms: &'a [(u32, i64)],
    pub(crate) box_lower: i64,
    pub(crate) box_upper: i64,
    pub(crate) free_lower: SideFreedom,
    pub(crate) free_upper: SideFreedom,
}

pub(crate) struct PolishEvalContext<'a> {
    pub(crate) cols: &'a [PolishCol],
    pub(crate) rows: &'a [PolishRow<'a>],
    pub(crate) costs_min: &'a [i64],
    pub(crate) offset_min: i128,
    pub(crate) col_statuses: &'a [simplex_basis::Status],
    pub(crate) row_statuses: &'a [simplex_basis::Status],
    pub(crate) nonbasic_rows: &'a [u32],
}

#[derive(Clone, Copy)]
enum SignClass {
    Zero,
    Positive,
    Negative,
}

impl SignClass {
    const fn of_i128(v: i128) -> Self {
        if v == 0 {
            Self::Zero
        } else if v > 0 {
            Self::Positive
        } else {
            Self::Negative
        }
    }

    fn of_big(v: &BigInt) -> Self {
        if v.is_zero() {
            Self::Zero
        } else if v.is_positive() {
            Self::Positive
        } else {
            Self::Negative
        }
    }
}

pub(crate) fn normalize_positive_den(nums: &mut [BigInt], den: &mut BigInt) {
    if den.is_negative() {
        *den = -&*den;
        for num in nums {
            *num = -&*num;
        }
    }
}

pub(crate) fn verify_duals_and_bound(
    ctx: &PolishEvalContext<'_>,
    y_n_nums: &[BigInt],
    y_den: &BigInt,
) -> Option<number::Rational> {
    if !y_den.is_positive() {
        return None;
    }
    if let Some(den_i128) = y_den.to_i128()
        && let Some(y_i128) = y_n_nums
            .iter()
            .map(BigInt::to_i128)
            .collect::<Option<Vec<_>>>()
        && let Some(res) = verify_duals_and_bound_i128(ctx, &y_i128, den_i128)
    {
        return res;
    }

    verify_duals_and_bound_big(ctx, y_n_nums, y_den)
}

fn nonbasic_row_side(row: &PolishRow<'_>, status: simplex_basis::Status) -> Option<i64> {
    match status {
        simplex_basis::Status::Basic => None,
        simplex_basis::Status::Lower => Some(row.box_lower),
        simplex_basis::Status::Upper => Some(row.box_upper),
    }
}

fn dual_row_sign_ok(row: &PolishRow<'_>, status: simplex_basis::Status, sign: SignClass) -> bool {
    let Some(val) = nonbasic_row_side(row, status) else {
        return false;
    };
    let at_lo = !row.free_lower.is_free() && val == row.box_lower;
    let at_hi = !row.free_upper.is_free() && val == row.box_upper;
    match sign {
        SignClass::Zero => true,
        SignClass::Positive => at_lo,
        SignClass::Negative => at_hi,
    }
}

fn rc_sign_ok(col: &PolishCol, status: simplex_basis::Status, sign: SignClass) -> bool {
    if !col.free_lower.is_free() && !col.free_upper.is_free() && col.lower == col.upper {
        return true;
    }
    match status {
        simplex_basis::Status::Basic => matches!(sign, SignClass::Zero),
        simplex_basis::Status::Lower if col.free_lower.is_free() => matches!(sign, SignClass::Zero),
        simplex_basis::Status::Upper if col.free_upper.is_free() => matches!(sign, SignClass::Zero),
        simplex_basis::Status::Lower => !matches!(sign, SignClass::Negative),
        simplex_basis::Status::Upper => !matches!(sign, SignClass::Positive),
    }
}

fn rational_from_i128_pair(num: i128, den: i128) -> number::Rational {
    number::Rational::new(num, den).unwrap_or_else(|_| {
        number::Rational::from_big(BigRational::new(BigInt::from(num), BigInt::from(den)))
    })
}

fn rational_from_big_pair(num: &BigInt, den: &BigInt) -> number::Rational {
    if num.is_zero() {
        return number::Rational::zero();
    }
    if let (Some(n), Some(d)) = (num.to_i128(), den.to_i128())
        && d != 0
    {
        return rational_from_i128_pair(n, d);
    }

    number::Rational::from_bigint_parts(num.clone(), den.clone())
        .unwrap_or_else(|_| number::Rational::from_big(BigRational::new(num.clone(), den.clone())))
}

fn compute_rc_i128(
    ctx: &PolishEvalContext<'_>,
    y_n_nums: &[i128],
    y_den: i128,
) -> Option<Option<Vec<i128>>> {
    for (&r_slot, &y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        let status = *ctx.row_statuses.get(r_idx)?;
        if !dual_row_sign_ok(row, status, SignClass::of_i128(y)) {
            return Some(None);
        }
    }

    let mut rc_nums = Vec::with_capacity(ctx.cols.len());
    for &c in ctx.costs_min {
        rc_nums.push(i128::from(c).checked_mul(y_den)?);
    }
    for (&r_slot, &y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        if y == 0 {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        for &(c_slot, coeff) in row.terms {
            let c_idx = usize::try_from(c_slot).ok()?;
            let prod = i128::from(coeff).checked_mul(y)?;
            let slot = rc_nums.get_mut(c_idx)?;
            *slot = slot.checked_sub(prod)?;
        }
    }

    for ((col, &status), &rc) in ctx.cols.iter().zip(ctx.col_statuses).zip(&rc_nums) {
        if !rc_sign_ok(col, status, SignClass::of_i128(rc)) {
            return Some(None);
        }
    }

    Some(Some(rc_nums))
}

fn verify_duals_and_bound_i128(
    ctx: &PolishEvalContext<'_>,
    y_n_nums: &[i128],
    y_den: i128,
) -> Option<Option<number::Rational>> {
    let rc_nums = match compute_rc_i128(ctx, y_n_nums, y_den)? {
        Some(rc) => rc,
        None => return Some(None),
    };

    let mut obj_num = ctx.offset_min.checked_mul(y_den)?;
    for (&r_slot, &y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        if y == 0 {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        let side = if y > 0 { row.box_lower } else { row.box_upper };
        obj_num = obj_num.checked_add(y.checked_mul(i128::from(side))?)?;
    }
    for (col, &rc) in ctx.cols.iter().zip(&rc_nums) {
        if rc == 0 {
            continue;
        }
        let side = if rc > 0 { col.lower } else { col.upper };
        obj_num = obj_num.checked_add(rc.checked_mul(i128::from(side))?)?;
    }

    Some(Some(rational_from_i128_pair(obj_num, y_den)))
}

fn compute_rc_big(
    ctx: &PolishEvalContext<'_>,
    y_n_nums: &[BigInt],
    y_den: &BigInt,
) -> Option<Vec<BigInt>> {
    for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        let status = *ctx.row_statuses.get(r_idx)?;
        if !dual_row_sign_ok(row, status, SignClass::of_big(y)) {
            return None;
        }
    }

    let mut rc_nums: Vec<BigInt> = ctx
        .costs_min
        .iter()
        .map(|&c| BigInt::from(c) * y_den)
        .collect();
    for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        if y.is_zero() {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        for &(c_slot, coeff) in row.terms {
            let c_idx = usize::try_from(c_slot).ok()?;
            if let Some(rc) = rc_nums.get_mut(c_idx) {
                *rc -= y * coeff;
            }
        }
    }

    for ((col, &status), rc) in ctx.cols.iter().zip(ctx.col_statuses).zip(&rc_nums) {
        if !rc_sign_ok(col, status, SignClass::of_big(rc)) {
            return None;
        }
    }

    Some(rc_nums)
}

fn verify_duals_and_bound_big(
    ctx: &PolishEvalContext<'_>,
    y_n_nums: &[BigInt],
    y_den: &BigInt,
) -> Option<number::Rational> {
    let rc_nums = compute_rc_big(ctx, y_n_nums, y_den)?;
    let mut obj_num = BigInt::from(ctx.offset_min) * y_den;

    for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        if y.is_zero() {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        let side = if y.is_positive() {
            row.box_lower
        } else {
            row.box_upper
        };
        obj_num += y * side;
    }
    for (col, rc) in ctx.cols.iter().zip(&rc_nums) {
        if rc.is_zero() {
            continue;
        }
        let side = if rc.is_positive() {
            col.lower
        } else {
            col.upper
        };
        obj_num += rc * side;
    }

    Some(rational_from_big_pair(&obj_num, y_den))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_exact::{number, value};
    use milp_simplex::{model as simplex_model, policy as simplex_policy, session, solve};

    use crate::kernel::model;
    use crate::lp_bridge::verify;
    use crate::policy;

    #[test]
    fn dummy_clock_guard_keeps_search_clock_invariant_across_verification() {
        let mut sb = simplex_model::builder::Builder::new();
        let x0 = sb
            .column(simplex_model::column::Bounds::new(0, 5).unwrap())
            .unwrap();
        let (mut sb, _obj) = sb
            .objective(simplex_model::term::Terms::from_values([(x0, 2)]).unwrap())
            .unwrap();
        sb.row(
            simplex_model::term::Terms::from_values([(x0, 1)]).unwrap(),
            domain::Range::AtLeast(3),
        )
        .unwrap();
        let sm = Arc::new(sb.build());

        let sp = simplex_policy::SimplexPolicy {
            bound: simplex_policy::BoundEvaluationPolicy::Direct,
            ..Default::default()
        };
        let mut sess = session::Session::new(Arc::clone(&sm), sp);

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(200)))
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);
        let pd = match sess.solve_with_clock(req, None, &mut clk).unwrap() {
            solve::Outcome::Optimal(view) => {
                // SteeringOnly skips safe bound reconstruction cleanly.
                let t_steer = clk.spent_sub_ticks();
                let steer = verify::extract_safe_bounds(
                    &view,
                    policy::BoundEvalMode::SteeringOnly,
                    &mut clk,
                )
                .unwrap();
                assert!(steer.safe_bound.is_none());
                assert_eq!(clk.spent_sub_ticks(), t_steer);

                // Direct reconstructs via safe_direct() inside DummyClockGuard without shifting clock!
                let direct =
                    verify::extract_safe_bounds(&view, policy::BoundEvalMode::Direct, &mut clk)
                        .unwrap();
                assert!(direct.safe_bound.is_some());
                assert_eq!(clk.spent_sub_ticks(), t_steer);

                view.primal_dual().unwrap()
            }
            _ => panic!("expected optimal test LP"),
        };

        if let Some(pd_cert) = pd {
            let before = clk.spent_sub_ticks();
            verify::verify_primal_dual(&sess, &pd_cert, &mut clk).unwrap();
            assert_eq!(clk.spent_sub_ticks(), before);
        }
    }

    #[test]
    fn rational_verifier_validates_mixed_model_inside_dummy_clock() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 10).unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 1)],
            domain::Range::AtLeast(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let r2 = number::Rational::from_value(value::Value::from_i128(2));
        let r1 = number::Rational::from_value(value::Value::from_i128(1));
        verify::verify_exact_rational_candidate(&km, &[r2, r1], &mut clk).unwrap();
        assert_eq!(clk.spent_sub_ticks(), 0);
    }

    #[test]
    fn direct_mode_meters_correction_fallback_and_skips_reduced_cost_correction() {
        let mut sb = simplex_model::builder::Builder::new();
        let w = sb
            .steered(
                simplex_model::column::Bounds::new(-(1 << 20), 1 << 20).unwrap(),
                simplex_model::column::Steering::BOTH,
            )
            .unwrap();
        let x0 = sb
            .column(simplex_model::column::Bounds::new(0, 4).unwrap())
            .unwrap();
        sb.row(
            simplex_model::term::Terms::from_values([(w, 3), (x0, 1)]).unwrap(),
            domain::Range::Equal(0),
        )
        .unwrap();
        let (sb, _) = sb
            .objective(simplex_model::term::Terms::from_values([(w, 1), (x0, 1)]).unwrap())
            .unwrap();
        let sm = Arc::new(sb.build());

        let mut sess = session::Session::new(
            Arc::clone(&sm),
            simplex_policy::SimplexPolicy {
                bound: simplex_policy::BoundEvaluationPolicy::Direct,
                ..Default::default()
            },
        );
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(200)))
            .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);

        let view = match sess.solve_with_clock(req, None, &mut clk).unwrap() {
            solve::Outcome::Optimal(view) => view,
            other => panic!("expected optimal steered LP, got {other:?}"),
        };
        assert_eq!(view.safe_direct().unwrap(), None);

        // extract_safe_reduced_costs returns None immediately when safe_direct() is None,
        // never triggering unmetered free-column correction inside DummyClockGuard.
        let t_before_rc = clk.spent_sub_ticks();
        let rc = verify::extract_safe_reduced_costs(
            &view,
            &[w, x0],
            &[column::Integrality::Integer; 2],
            policy::BoundEvalMode::Direct,
            &mut clk,
        )
        .unwrap();
        assert!(rc.is_none());
        assert_eq!(clk.spent_sub_ticks(), t_before_rc);
        assert_eq!(clk.family_count(clock::CounterFamily::Correction384), 0);
        assert_eq!(clk.family_count(clock::CounterFamily::CorrectionWide), 0);

        // extract_safe_bounds under Direct meters the fallback correction once onto DetClock.
        let extracted =
            verify::extract_safe_bounds(&view, policy::BoundEvalMode::Direct, &mut clk).unwrap();
        assert!(extracted.safe_bound.is_some());
        let t_after = clk.spent_sub_ticks();
        assert!(t_after > t_before_rc);
        assert!(
            clk.family_count(clock::CounterFamily::Correction384) > 0
                || clk.family_count(clock::CounterFamily::CorrectionWide) > 0
        );

        // A second extract_safe_bounds on the same View does not double-charge DetClock.
        let extracted2 =
            verify::extract_safe_bounds(&view, policy::BoundEvalMode::Direct, &mut clk).unwrap();
        assert_eq!(extracted2.safe_bound, extracted.safe_bound);
        assert_eq!(clk.spent_sub_ticks(), t_after);
    }
}
