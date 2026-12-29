//! Incremental exact 384-bit [`Wide`] row-activity cache and checked integer helpers shared
//! across presolve passes.

use std::cmp::Ordering;

use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, Endpoint, Interval};
use milp_core::index::{BitSet, IndexVec};
use milp_exact::wide::Wide;

use crate::error::Error;

/// Arithmetic direction for updating a cached row activity accumulator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TermOp {
    Add,
    Sub,
}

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
    fn apply(&mut self, end: TermEnd, op: TermOp) -> bool {
        match end {
            TermEnd::Inf => {
                self.inf = match op {
                    TermOp::Add => self.inf.saturating_add(1),
                    TermOp::Sub => self.inf.saturating_sub(1),
                };
                true
            }
            TermEnd::Finite(v) => {
                let w = Wide::from_i128(v);
                let next = match op {
                    TermOp::Add => self.sum.checked_add(&w),
                    TermOp::Sub => self.sum.checked_sub(&w),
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

/// Lower and upper activity bounds for one constraint row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RowActivity {
    /// Lower activity bound accumulator.
    pub(super) lo: ActivityEnd,
    /// Upper activity bound accumulator.
    pub(super) hi: ActivityEnd,
}

/// Exact activity state of a single row, preventing reads of stale overflowed accumulators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RowActivityState {
    Exact(RowActivity),
    Overflowed,
}

impl Default for RowActivityState {
    fn default() -> Self {
        Self::Exact(RowActivity::default())
    }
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
    states: IndexVec<LpRow, RowActivityState>,
}

impl RowBoundsCache {
    pub(super) fn new(row_count: usize) -> Result<Self, Error> {
        Ok(Self {
            states: IndexVec::try_constant(row_count, RowActivityState::default())?,
        })
    }

    pub(super) fn apply_term(
        &mut self,
        row: LpRow,
        lo: TermEnd,
        hi: TermEnd,
        op: TermOp,
    ) -> Result<(), Error> {
        let slot = self.states.get_mut(row).ok_or(Error::DimensionMismatch)?;
        let RowActivityState::Exact(act) = slot else {
            return Ok(());
        };
        if !act.lo.apply(lo, op) || !act.hi.apply(hi, op) {
            *slot = RowActivityState::Overflowed;
        }
        Ok(())
    }

    /// Returns cached exact activity bounds for `row`, or `None` if `row` overflowed `Wide`.
    #[must_use]
    pub(super) fn activity(&self, row: LpRow) -> Option<RowActivity> {
        match self.states.get(row)? {
            RowActivityState::Exact(act) => Some(*act),
            RowActivityState::Overflowed => None,
        }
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
        *self.states.get_mut(row).ok_or(Error::DimensionMismatch)? = RowActivityState::default();
        for &(col, coeff) in entries {
            if !active_cols.contains(col) || coeff.is_zero() {
                continue;
            }
            let bounds = *var_bounds.get(col).ok_or(Error::DimensionMismatch)?;
            let (lo, hi) = term_pair(coeff, bounds);
            self.apply_term(row, lo, hi, TermOp::Add)?;
        }
        Ok(())
    }
}
