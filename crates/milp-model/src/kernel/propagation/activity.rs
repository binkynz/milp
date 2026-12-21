//! Exact `i128` linear row and cardinality activity accumulators and term-spread bounds.

use milp_core::domain;
use milp_core::problem::column;

use crate::kernel::{model, trail};

/// Exact `i128` minimum/maximum row activity accumulator paired with free-term counts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowActivity {
    /// Sum of finite minimum-activity term contributions.
    pub min_finite: i128,
    /// Sum of finite maximum-activity term contributions.
    pub max_finite: i128,
    /// Number of terms contributing `-infinity` to minimum activity.
    pub free_min: u32,
    /// Number of terms contributing `+infinity` to maximum activity.
    pub free_max: u32,
    /// Number of terms whose `i128` product or sum overflowed.
    pub overflow_terms: u32,
}

impl RowActivity {
    /// Computes exact min/max activity over `terms` and active `boxes`.
    #[must_use]
    pub fn compute(terms: &[model::CsrTerm], boxes: &[trail::ColBox]) -> Self {
        let mut act = Self::default();
        for term in terms {
            let Some(&cbox) = boxes.get(term.column.slot()) else {
                act.overflow_terms = act.overflow_terms.saturating_add(1);
                continue;
            };
            act.add_term(term.coeff, cbox);
        }

        act
    }

    fn term_ends(coeff: i64, cbox: trail::ColBox) -> (Option<i128>, Option<i128>) {
        if coeff == 0 {
            return (Some(0), Some(0));
        }
        let a = i128::from(coeff);
        let mul = |ep: domain::Endpoint| ep.finite().and_then(|v| a.checked_mul(i128::from(v)));
        if coeff > 0 {
            (mul(cbox.lower), mul(cbox.upper))
        } else {
            (mul(cbox.upper), mul(cbox.lower))
        }
    }

    pub(super) fn add_term(&mut self, coeff: i64, cbox: trail::ColBox) {
        let (lo, hi) = Self::term_ends(coeff, cbox);
        match lo {
            Some(v) => match self.min_finite.checked_add(v) {
                Some(sum) => self.min_finite = sum,
                None => self.overflow_terms = self.overflow_terms.saturating_add(1),
            },
            None => self.free_min = self.free_min.saturating_add(1),
        }
        match hi {
            Some(v) => match self.max_finite.checked_add(v) {
                Some(sum) => self.max_finite = sum,
                None => self.overflow_terms = self.overflow_terms.saturating_add(1),
            },
            None => self.free_max = self.free_max.saturating_add(1),
        }
    }

    /// Incrementally updates activity in `O(1)` when a column interval changes,
    /// returning `false` if a full recomputation is needed (e.g. overflow recovery).
    pub(super) fn try_adjust_term(
        &mut self,
        coeff: i64,
        old_box: trail::ColBox,
        new_box: trail::ColBox,
    ) -> bool {
        if self.overflow_terms > 0 {
            return false;
        }
        let (old_lo, old_hi) = Self::term_ends(coeff, old_box);
        let (new_lo, new_hi) = Self::term_ends(coeff, new_box);

        match (old_lo, new_lo) {
            (Some(ov), Some(nv)) => {
                let Some(next) = self
                    .min_finite
                    .checked_sub(ov)
                    .and_then(|x| x.checked_add(nv))
                else {
                    return false;
                };
                self.min_finite = next;
            }
            (None, Some(nv)) => {
                self.free_min = self.free_min.saturating_sub(1);
                let Some(next) = self.min_finite.checked_add(nv) else {
                    return false;
                };
                self.min_finite = next;
            }
            (Some(ov), None) => {
                self.free_min = self.free_min.saturating_add(1);
                let Some(next) = self.min_finite.checked_sub(ov) else {
                    return false;
                };
                self.min_finite = next;
            }
            (None, None) => {}
        }

        match (old_hi, new_hi) {
            (Some(ov), Some(nv)) => {
                let Some(next) = self
                    .max_finite
                    .checked_sub(ov)
                    .and_then(|x| x.checked_add(nv))
                else {
                    return false;
                };
                self.max_finite = next;
            }
            (None, Some(nv)) => {
                self.free_max = self.free_max.saturating_sub(1);
                let Some(next) = self.max_finite.checked_add(nv) else {
                    return false;
                };
                self.max_finite = next;
            }
            (Some(ov), None) => {
                self.free_max = self.free_max.saturating_add(1);
                let Some(next) = self.max_finite.checked_sub(ov) else {
                    return false;
                };
                self.max_finite = next;
            }
            (None, None) => {}
        }

        true
    }

    pub(super) fn is_infeasible(self, range: domain::Range) -> bool {
        if self.overflow_terms > 0 {
            return false;
        }
        let (lo, hi) = range.bounds();
        if let Some(min_req) = lo
            && self.free_max == 0
            && self.max_finite < i128::from(min_req)
        {
            return true;
        }
        if let Some(max_req) = hi
            && self.free_min == 0
            && self.min_finite > i128::from(max_req)
        {
            return true;
        }

        false
    }

    pub(super) fn always_satisfied(self, range: domain::Range) -> bool {
        if self.overflow_terms > 0 {
            return false;
        }
        let (lo, hi) = range.bounds();
        if let Some(min_req) = lo
            && (self.free_min > 0 || self.min_finite < i128::from(min_req))
        {
            return false;
        }
        if let Some(max_req) = hi
            && (self.free_max > 0 || self.max_finite > i128::from(max_req))
        {
            return false;
        }

        true
    }

    pub(super) fn residual_min(self, term_coeff: i64, cbox: trail::ColBox) -> Option<i128> {
        if self.overflow_terms > 0 {
            return None;
        }
        let (t_min, _) = Self::term_ends(term_coeff, cbox);
        match (self.free_min, t_min) {
            (0, Some(v)) => self.min_finite.checked_sub(v),
            (1, None) => Some(self.min_finite),
            _ => None,
        }
    }

    pub(super) fn residual_max(self, term_coeff: i64, cbox: trail::ColBox) -> Option<i128> {
        if self.overflow_terms > 0 {
            return None;
        }
        let (_, t_max) = Self::term_ends(term_coeff, cbox);
        match (self.free_max, t_max) {
            (0, Some(v)) => self.max_finite.checked_sub(v),
            (1, None) => Some(self.max_finite),
            _ => None,
        }
    }
}

/// Residual count summary for a native binary cardinality constraint.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CardActivity {
    /// Count of member variables fixed to `1`.
    pub fixed_ones: u32,
    /// Count of member variables that can still take `1` (`upper >= 1`).
    pub max_possible_ones: u32,
}

impl CardActivity {
    pub(super) fn compute(cols: &[column::Id], boxes: &[trail::ColBox]) -> Self {
        let mut fixed_ones = 0_u32;
        let mut max_possible_ones = 0_u32;
        for &col in cols {
            if let Some(&cbox) = boxes.get(col.slot()) {
                if Self::is_one(cbox) {
                    fixed_ones = fixed_ones.saturating_add(1);
                }
                if Self::can_be_one(cbox) {
                    max_possible_ones = max_possible_ones.saturating_add(1);
                }
            }
        }

        Self {
            fixed_ones,
            max_possible_ones,
        }
    }

    pub(super) fn is_one(cbox: trail::ColBox) -> bool {
        matches!(cbox.lower, domain::Endpoint::Finite(v) if v >= 1)
    }

    pub(super) fn can_be_one(cbox: trail::ColBox) -> bool {
        !matches!(cbox.upper, domain::Endpoint::Finite(v) if v <= 0)
    }
}

pub(super) fn compute_row_max_spread(
    terms: &[model::CsrTerm],
    boxes: &[trail::ColBox],
) -> Option<i128> {
    terms.iter().try_fold(0_i128, |acc, term| {
        let cbox = boxes.get(term.column.slot())?;
        Some(acc.max(term_spread(term.coeff, *cbox)?))
    })
}

/// `|coeff| * (upper - lower)` of one row term, `None` when unbounded or overflowing.
pub(super) fn term_spread(coeff: i64, cbox: trail::ColBox) -> Option<i128> {
    if coeff == 0 {
        return Some(0);
    }
    let width = i128::from(cbox.upper.finite()?).checked_sub(i128::from(cbox.lower.finite()?))?;
    i128::from(coeff).checked_abs()?.checked_mul(width)
}

/// Maximum of two spread bounds, where `None` is an unbounded spread.
pub(super) fn max_spread_bound(a: Option<i128>, b: Option<i128>) -> Option<i128> {
    Some(a?.max(b?))
}
