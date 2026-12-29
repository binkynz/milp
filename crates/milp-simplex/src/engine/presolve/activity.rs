//! Incremental exact 384-bit [`Wide`] row-activity cache and checked integer helpers shared
//! across presolve passes.

use std::cmp::Ordering;

use milp_core::domain::{Endpoint, Interval};
use milp_core::index::{BitSet, IndexVec};
use milp_exact::wide::Wide;

use crate::engine::types::{Coeff, Error, LpCol, LpRow};

/// Endpoint contribution of a single `coeff * x_j` term to row activity bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TermEnd {
    Finite(i128),
    Inf,
}

/// Lower and upper activity bounds for one constraint row, valid when `overflowed` is unset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RowActivity {
    /// Exact finite sum of lower contributions (meaningful when `lo_inf == 0`).
    pub(super) lo: Wide,
    /// Number of active nonzeros contributing `-∞` to the lower activity bound.
    pub(super) lo_inf: u32,
    /// Exact finite sum of upper contributions (meaningful when `hi_inf == 0`).
    pub(super) hi: Wide,
    /// Number of active nonzeros contributing `+∞` to the upper activity bound.
    pub(super) hi_inf: u32,
}

/// Exact product `coeff * bound` (never overflows `i128` because `Coeff` forbids `i64::MIN`).
fn term_prod(coeff: Coeff, bound: Endpoint<Coeff>) -> TermEnd {
    match bound {
        Endpoint::Finite(b) => TermEnd::Finite(i128::from(coeff.get()) * i128::from(b.get())),
        Endpoint::Unbounded => TermEnd::Inf,
    }
}

/// Returns `(lo_contrib, hi_contrib)` of `coeff * x` for `x in bounds`.
pub(super) fn term_pair(coeff: Coeff, bounds: Interval<Coeff>) -> (TermEnd, TermEnd) {
    match coeff.get().cmp(&0) {
        Ordering::Greater => (
            term_prod(coeff, *bounds.lower()),
            term_prod(coeff, *bounds.upper()),
        ),
        Ordering::Less => (
            term_prod(coeff, *bounds.upper()),
            term_prod(coeff, *bounds.lower()),
        ),
        Ordering::Equal => (TermEnd::Finite(0), TermEnd::Finite(0)),
    }
}

/// Incremental exact row-activity cache avoiding duplicate activity calculators across passes.
#[derive(Clone, Debug)]
pub(super) struct RowBoundsCache {
    lo_sum: IndexVec<LpRow, Wide>,
    hi_sum: IndexVec<LpRow, Wide>,
    lo_inf: IndexVec<LpRow, u32>,
    hi_inf: IndexVec<LpRow, u32>,
    overflowed: BitSet<LpRow>,
}

impl RowBoundsCache {
    pub(super) fn new(row_count: usize, row_u32: u32) -> Result<Self, Error> {
        Ok(Self {
            lo_sum: IndexVec::try_constant(row_count, Wide::ZERO)?,
            hi_sum: IndexVec::try_constant(row_count, Wide::ZERO)?,
            lo_inf: IndexVec::try_constant(row_count, 0)?,
            hi_inf: IndexVec::try_constant(row_count, 0)?,
            overflowed: BitSet::new(row_u32),
        })
    }

    pub(super) fn apply_term(
        &mut self,
        row: LpRow,
        lo: TermEnd,
        hi: TermEnd,
        add: bool,
    ) -> Result<(), Error> {
        if self.overflowed.contains(row) {
            return Ok(());
        }
        let lo_sum = self.lo_sum.get_mut(row).ok_or(Error::DimensionMismatch)?;
        let lo_inf = self.lo_inf.get_mut(row).ok_or(Error::DimensionMismatch)?;
        if !apply_end(lo_sum, lo_inf, lo, add) {
            let _ = self.overflowed.insert(row);
            return Ok(());
        }
        let hi_sum = self.hi_sum.get_mut(row).ok_or(Error::DimensionMismatch)?;
        let hi_inf = self.hi_inf.get_mut(row).ok_or(Error::DimensionMismatch)?;
        if !apply_end(hi_sum, hi_inf, hi, add) {
            let _ = self.overflowed.insert(row);
        }
        Ok(())
    }

    /// Returns cached exact activity bounds for `row`, or `None` if `row` overflowed `Wide`.
    #[must_use]
    pub(super) fn activity(&self, row: LpRow) -> Option<RowActivity> {
        if self.overflowed.contains(row) {
            return None;
        }
        Some(RowActivity {
            lo: *self.lo_sum.get(row)?,
            lo_inf: *self.lo_inf.get(row)?,
            hi: *self.hi_sum.get(row)?,
            hi_inf: *self.hi_inf.get(row)?,
        })
    }

    /// Returns exact activity bounds of `row` excluding the term `(coeff, bounds)` for one column.
    #[must_use]
    pub(super) fn activity_excluding(
        &self,
        row: LpRow,
        coeff: Coeff,
        bounds: Interval<Coeff>,
    ) -> Option<RowActivity> {
        let mut act = self.activity(row)?;
        let (lo_t, hi_t) = term_pair(coeff, bounds);
        match lo_t {
            TermEnd::Inf => act.lo_inf = act.lo_inf.checked_sub(1)?,
            TermEnd::Finite(v) => act.lo = act.lo.checked_sub(&Wide::from_i128(v))?,
        }
        match hi_t {
            TermEnd::Inf => act.hi_inf = act.hi_inf.checked_sub(1)?,
            TermEnd::Finite(v) => act.hi = act.hi.checked_sub(&Wide::from_i128(v))?,
        }
        Some(act)
    }

    pub(super) fn reset_row(
        &mut self,
        row: LpRow,
        entries: &[(LpCol, Coeff)],
        active_cols: &BitSet<LpCol>,
        var_bounds: &IndexVec<LpCol, Interval<Coeff>>,
    ) -> Result<(), Error> {
        self.overflowed.remove(row);
        *self.lo_sum.get_mut(row).ok_or(Error::DimensionMismatch)? = Wide::ZERO;
        *self.hi_sum.get_mut(row).ok_or(Error::DimensionMismatch)? = Wide::ZERO;
        *self.lo_inf.get_mut(row).ok_or(Error::DimensionMismatch)? = 0;
        *self.hi_inf.get_mut(row).ok_or(Error::DimensionMismatch)? = 0;
        for &(col, coeff) in entries {
            if !active_cols.contains(col) || coeff.is_zero() {
                continue;
            }
            let bounds = *var_bounds.get(col).ok_or(Error::DimensionMismatch)?;
            let (lo, hi) = term_pair(coeff, bounds);
            self.apply_term(row, lo, hi, true)?;
        }
        Ok(())
    }
}

fn apply_end(sum: &mut Wide, inf_count: &mut u32, end: TermEnd, add: bool) -> bool {
    match end {
        TermEnd::Inf => {
            *inf_count = if add {
                inf_count.saturating_add(1)
            } else {
                inf_count.saturating_sub(1)
            };
            true
        }
        TermEnd::Finite(v) => {
            let w = Wide::from_i128(v);
            let next = if add {
                sum.checked_add(&w)
            } else {
                sum.checked_sub(&w)
            };
            if let Some(val) = next {
                *sum = val;
                true
            } else {
                false
            }
        }
    }
}

/// Converts a `Wide` integer to [`Coeff`] if it lies in `[i64::MIN + 1, i64::MAX]`.
#[must_use]
pub(super) fn wide_to_coeff(value: Wide) -> Option<Coeff> {
    value.to_i64().and_then(Coeff::from_non_min)
}

/// Exact integer quotient `num / den` as [`Coeff`] only when remainder is zero and result fits.
#[must_use]
pub(super) fn exact_div_coeff(num: Wide, den: Coeff) -> Option<Coeff> {
    if den.is_zero() {
        return None;
    }
    let d = Wide::from_i64(den.get());
    let (q, r) = num.div_rem(&d)?;
    if r != Wide::ZERO {
        return None;
    }
    wide_to_coeff(q)
}

/// Exact integer quotient `num / den` in `i128` as [`Coeff`] when remainder is zero and fits.
#[must_use]
pub(super) fn exact_div_i128_coeff(num: i128, den: Coeff) -> Option<Coeff> {
    let d = i128::from(den.get());
    if d == 0 || num % d != 0 {
        return None;
    }
    let q = i64::try_from(num / d).ok()?;
    Coeff::from_non_min(q)
}

/// Compares `Wide` against a finite `Coeff` endpoint.
#[must_use]
pub(super) fn cmp_wide_coeff(w: Wide, c: Coeff) -> Ordering {
    w.cmp(&Wide::from_i64(c.get()))
}
