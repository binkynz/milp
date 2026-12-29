//! Incremental exact 384-bit [`Wide`] row-activity cache and checked integer helpers shared
//! across presolve passes.

use std::cmp::Ordering;

use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, Endpoint, Interval};
use milp_core::index::{BitSet, IndexVec};
use milp_exact::wide::Wide;

use crate::error::Error;

/// Endpoint contribution of a single `coeff * x_j` term to row activity bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TermEnd {
    Finite(i128),
    Inf,
}

/// One side (lower or upper) of an exact row-activity bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ActivityEnd {
    /// Exact finite sum of contributing terms (meaningful when `inf == 0`).
    pub(super) sum: Wide,
    /// Number of active nonzeros contributing an infinite bound.
    pub(super) inf: u32,
}

impl Default for ActivityEnd {
    fn default() -> Self {
        Self {
            sum: Wide::ZERO,
            inf: 0,
        }
    }
}

impl ActivityEnd {
    fn apply(&mut self, end: TermEnd, add: bool) -> bool {
        match end {
            TermEnd::Inf => {
                self.inf = if add {
                    self.inf.saturating_add(1)
                } else {
                    self.inf.saturating_sub(1)
                };
                true
            }
            TermEnd::Finite(v) => {
                let w = Wide::from_i128(v);
                let next = if add {
                    self.sum.checked_add(&w)
                } else {
                    self.sum.checked_sub(&w)
                };
                if let Some(val) = next {
                    self.sum = val;
                    true
                } else {
                    false
                }
            }
        }
    }

    fn checked_sub(self, end: TermEnd) -> Option<Self> {
        match end {
            TermEnd::Inf => Some(Self {
                sum: self.sum,
                inf: self.inf.checked_sub(1)?,
            }),
            TermEnd::Finite(v) => Some(Self {
                sum: self.sum.checked_sub(&Wide::from_i128(v))?,
                inf: self.inf,
            }),
        }
    }
}

/// Lower and upper activity bounds for one constraint row, valid when `overflowed` is unset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RowActivity {
    /// Lower activity bound accumulator.
    pub(super) lo: ActivityEnd,
    /// Upper activity bound accumulator.
    pub(super) hi: ActivityEnd,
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
    activities: IndexVec<LpRow, RowActivity>,
    overflowed: BitSet<LpRow>,
}

impl RowBoundsCache {
    pub(super) fn new(row_count: usize, row_u32: u32) -> Result<Self, Error> {
        Ok(Self {
            activities: IndexVec::try_constant(row_count, RowActivity::default())?,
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
        let act = self
            .activities
            .get_mut(row)
            .ok_or(Error::DimensionMismatch)?;
        if !act.lo.apply(lo, add) || !act.hi.apply(hi, add) {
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
        self.activities.get(row).copied()
    }

    /// Returns exact activity bounds of `row` excluding the term `(coeff, bounds)` for one column.
    #[must_use]
    pub(super) fn activity_excluding(
        &self,
        row: LpRow,
        coeff: Coeff,
        bounds: Interval<Coeff>,
    ) -> Option<RowActivity> {
        let act = self.activity(row)?;
        let (lo_t, hi_t) = term_pair(coeff, bounds);
        Some(RowActivity {
            lo: act.lo.checked_sub(lo_t)?,
            hi: act.hi.checked_sub(hi_t)?,
        })
    }

    pub(super) fn reset_row(
        &mut self,
        row: LpRow,
        entries: &[(LpCol, Coeff)],
        active_cols: &BitSet<LpCol>,
        var_bounds: &IndexVec<LpCol, Interval<Coeff>>,
    ) -> Result<(), Error> {
        self.overflowed.remove(row);
        *self
            .activities
            .get_mut(row)
            .ok_or(Error::DimensionMismatch)? = RowActivity::default();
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
