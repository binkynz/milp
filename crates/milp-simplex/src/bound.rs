//! Exact bound maintenance, reversible tightening records, and implied row activities.
//!
//! All bound mutations validate endpoints against `i64::MIN` and interval consistency
//! (`lower <= upper`). Row activity bounds are computed using checked 384-bit [`Wide`]
//! arithmetic so redundancy checks never suffer floating-point rounding.

use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::index::IndexVec;
use milp_exact::wide::Wide;

use crate::error::Error;
use crate::model::Model;
use crate::slot::{Row, Var};
use crate::state::State;

/// Identifies whether a bound operation targets a structural variable or a row activity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    /// Structural decision variable bound.
    Var(Var),
    /// Constraint row activity bound.
    Row(Row),
}

/// Reversible record describing a single tightened bound endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Change {
    /// Variable or row whose bound changed.
    pub target: Target,
    /// Side (`Lower` or `Upper`) that was tightened.
    pub side: BoundSide,
    /// Endpoint value prior to tightening.
    pub previous: Endpoint<i64>,
    /// Endpoint value after tightening.
    pub next: Endpoint<i64>,
}

fn validate_endpoint(endpoint: Endpoint<i64>) -> Result<(), Error> {
    if matches!(endpoint, Endpoint::Finite(value) if value == i64::MIN) {
        return Err(Error::InvalidBound);
    }
    Ok(())
}

fn apply_tighten(
    current: &mut Interval<i64>,
    target: Target,
    side: BoundSide,
    bound: Endpoint<i64>,
) -> Result<Option<Change>, Error> {
    validate_endpoint(bound)?;
    let previous = *current.side(side);
    let updated = current
        .tighten(side, bound)
        .map_err(|_| Error::InvalidBound)?;
    let next = *updated.side(side);
    if next == previous {
        return Ok(None);
    }
    *current = updated;
    Ok(Some(Change {
        target,
        side,
        previous,
        next,
    }))
}

/// Tightens `side` of structural variable `var` in `state` to at least/most `bound`.
///
/// Returns `Ok(None)` when `bound` is no tighter than the current endpoint.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `var` is out of range, or
/// [`Error::InvalidBound`] if `bound` is `i64::MIN` or empties the interval.
pub fn tighten_var(
    state: &mut State,
    var: Var,
    side: BoundSide,
    bound: Endpoint<i64>,
) -> Result<Option<Change>, Error> {
    let slot = state
        .bounds_mut()
        .get_mut(var)
        .ok_or(Error::DimensionMismatch)?;
    apply_tighten(slot, Target::Var(var), side, bound)
}

/// Tightens `side` of constraint row `row` in `state` to at least/most `bound`.
///
/// Returns `Ok(None)` when `bound` is no tighter than the current endpoint.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `row` is out of range, or
/// [`Error::InvalidBound`] if `bound` is `i64::MIN` or empties the interval.
pub fn tighten_row(
    state: &mut State,
    row: Row,
    side: BoundSide,
    bound: Endpoint<i64>,
) -> Result<Option<Change>, Error> {
    let slot = state
        .row_bounds_mut()
        .get_mut(row)
        .ok_or(Error::DimensionMismatch)?;
    apply_tighten(slot, Target::Row(row), side, bound)
}

/// Restores the endpoint saved in `change` back onto `state`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `change.target` is out of range, or
/// [`Error::InvalidBound`] if restoring would produce an inverted interval.
pub fn restore(state: &mut State, change: &Change) -> Result<(), Error> {
    let interval = match change.target {
        Target::Var(var) => state
            .bounds_mut()
            .get_mut(var)
            .ok_or(Error::DimensionMismatch)?,
        Target::Row(row) => state
            .row_bounds_mut()
            .get_mut(row)
            .ok_or(Error::DimensionMismatch)?,
    };
    let (lower, upper) = match change.side {
        BoundSide::Lower => (change.previous, *interval.upper()),
        BoundSide::Upper => (*interval.lower(), change.previous),
    };
    *interval = Interval::new(lower, upper).map_err(|_| Error::InvalidBound)?;
    Ok(())
}

/// Exact implied activity interval `[min(A_row x), max(A_row x)]` over `bounds`.
///
/// Endpoints widen to [`Endpoint::Unbounded`] if any contributing variable is
/// unbounded on the extreme side or if intermediate `Wide` accumulation overflows.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `row` is out of bounds or `bounds` length
/// disagrees with `model.var_count()`.
pub fn implied_row_activity(
    model: &Model,
    bounds: &IndexVec<Var, Interval<i64>>,
    row: Row,
) -> Result<Interval<Wide>, Error> {
    if bounds.len() != model.var_count() {
        return Err(Error::DimensionMismatch);
    }
    let (vars, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;

    let mut lower: Option<Wide> = Some(Wide::ZERO);
    let mut upper: Option<Wide> = Some(Wide::ZERO);

    for (&var, &coeff) in vars.iter().zip(coeffs) {
        if coeff == 0 {
            continue;
        }
        let interval = bounds.get(var).ok_or(Error::DimensionMismatch)?;
        let a = Wide::from_i64(coeff);
        let (min_term, max_term) = if coeff > 0 {
            (
                endpoint_mul(a, *interval.lower()),
                endpoint_mul(a, *interval.upper()),
            )
        } else {
            (
                endpoint_mul(a, *interval.upper()),
                endpoint_mul(a, *interval.lower()),
            )
        };
        lower = checked_sum(lower, min_term);
        upper = checked_sum(upper, max_term);
    }

    let lo_end = lower.map_or(Endpoint::Unbounded, Endpoint::Finite);
    let hi_end = upper.map_or(Endpoint::Unbounded, Endpoint::Finite);
    Interval::new(lo_end, hi_end).map_err(|_| Error::InvalidBound)
}

/// Returns `true` when exact implied activity of `row` lies completely inside `row_bounds[row]`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `row` is out of range or table lengths disagree.
pub fn is_row_redundant(
    model: &Model,
    bounds: &IndexVec<Var, Interval<i64>>,
    row_bounds: &IndexVec<Row, Interval<i64>>,
    row: Row,
) -> Result<bool, Error> {
    if row_bounds.len() != model.row_count() {
        return Err(Error::DimensionMismatch);
    }
    let activity = implied_row_activity(model, bounds, row)?;
    let target = row_bounds.get(row).ok_or(Error::DimensionMismatch)?;
    let target_lo = target.lower().map(Wide::from_i64);
    let target_hi = target.upper().map(Wide::from_i64);

    let lo_ok = activity.lower().cmp_lower(&target_lo).is_ge();
    let hi_ok = activity.upper().cmp_upper(&target_hi).is_le();
    Ok(lo_ok && hi_ok)
}

/// Returns `true` when exact implied activity of `row` is disjoint from `row_bounds[row]`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `row` is out of range or table lengths disagree.
pub fn is_row_infeasible(
    model: &Model,
    bounds: &IndexVec<Var, Interval<i64>>,
    row_bounds: &IndexVec<Row, Interval<i64>>,
    row: Row,
) -> Result<bool, Error> {
    if row_bounds.len() != model.row_count() {
        return Err(Error::DimensionMismatch);
    }
    let activity = implied_row_activity(model, bounds, row)?;
    let target = row_bounds.get(row).ok_or(Error::DimensionMismatch)?;
    let target_lo = target.lower().map(Wide::from_i64);
    let target_hi = target.upper().map(Wide::from_i64);

    let above = activity.lower().cmp_lower(&target_hi).is_gt()
        && activity.lower().is_finite()
        && target_hi.is_finite();
    let below = activity.upper().cmp_upper(&target_lo).is_lt()
        && activity.upper().is_finite()
        && target_lo.is_finite();
    Ok(above || below)
}

fn endpoint_mul(coeff: Wide, endpoint: Endpoint<i64>) -> Option<Wide> {
    match endpoint {
        Endpoint::Finite(value) => coeff.checked_mul(&Wide::from_i64(value)),
        Endpoint::Unbounded => None,
    }
}

fn checked_sum(acc: Option<Wide>, term: Option<Wide>) -> Option<Wide> {
    match (acc, term) {
        (Some(a), Some(b)) => a.checked_add(&b),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
