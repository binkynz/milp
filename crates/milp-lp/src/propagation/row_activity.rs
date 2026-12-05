//! Exact `i128` minimum and maximum row activity accumulators.

use milp_core::domain;
use milp_core::model::column as model_col;

/// Active interval for one column, tracking free endpoints explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ColBox {
    pub(crate) lower: domain::Endpoint,
    pub(crate) upper: domain::Endpoint,
    pub(crate) integrality: model_col::Integrality,
}

fn side_to_endpoint(side: model_col::Side) -> domain::Endpoint {
    match side {
        model_col::Side::Finite(v) => domain::Endpoint::Finite(v),
        model_col::Side::Free => domain::Endpoint::Free,
    }
}

impl ColBox {
    pub(crate) fn from_column(col: &model_col::Column) -> Self {
        Self {
            lower: side_to_endpoint(col.lower()),
            upper: side_to_endpoint(col.upper()),
            integrality: col.integrality(),
        }
    }

    pub(crate) fn from_bounds(bounds: domain::Bounds, integrality: model_col::Integrality) -> Self {
        Self {
            lower: domain::Endpoint::Finite(bounds.lower()),
            upper: domain::Endpoint::Finite(bounds.upper()),
            integrality,
        }
    }
}

/// Exact `i128` minimum/maximum row activity paired with free-endpoint counts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowActivity {
    /// Sum of finite minimum-activity term contributions.
    pub min_finite: i128,
    /// Sum of finite maximum-activity term contributions.
    pub max_finite: i128,
    /// Number of terms contributing `-infinity` to minimum activity.
    pub free_min: u32,
    /// Number of terms contributing `+infinity` to maximum activity.
    pub free_max: u32,
    /// Number of terms whose contribution overflowed `i128` (treated as unbounded).
    pub overflow_terms: u32,
}

impl RowActivity {
    pub(crate) fn compute(terms: &[(model_col::Id, i64)], boxes: &[ColBox]) -> Self {
        let mut act = Self {
            min_finite: 0,
            max_finite: 0,
            free_min: 0,
            free_max: 0,
            overflow_terms: 0,
        };
        for &(col, coeff) in terms {
            let Some(&cbox) = boxes.get(col.slot()) else {
                act.overflow_terms = act.overflow_terms.saturating_add(1);
                continue;
            };
            act.add_term(coeff, cbox);
        }

        act
    }

    pub(crate) fn term_ends(coeff: i64, cbox: ColBox) -> (Option<i128>, Option<i128>) {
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

    fn add_term(&mut self, coeff: i64, cbox: ColBox) {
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

    pub(crate) fn update_term(&mut self, coeff: i64, prev: ColBox, next: ColBox) -> bool {
        if self.overflow_terms > 0 {
            return false;
        }
        let (old_lo, old_hi) = Self::term_ends(coeff, prev);
        let (new_lo, new_hi) = Self::term_ends(coeff, next);

        if !update_side(
            old_lo,
            new_lo,
            &mut self.min_finite,
            &mut self.free_min,
            &mut self.overflow_terms,
        ) {
            return false;
        }

        update_side(
            old_hi,
            new_hi,
            &mut self.max_finite,
            &mut self.free_max,
            &mut self.overflow_terms,
        )
    }
}

fn update_side(
    old_end: Option<i128>,
    new_end: Option<i128>,
    finite_sum: &mut i128,
    free_count: &mut u32,
    overflow_terms: &mut u32,
) -> bool {
    let next = match (old_end, new_end) {
        (Some(o), Some(n)) => n.checked_sub(o).and_then(|d| finite_sum.checked_add(d)),
        (None, Some(n)) => {
            *free_count = free_count.saturating_sub(1);
            finite_sum.checked_add(n)
        }
        (Some(o), None) => {
            *free_count = free_count.saturating_add(1);
            finite_sum.checked_sub(o)
        }
        (None, None) => return true,
    };

    match next {
        Some(val) => {
            *finite_sum = val;
            true
        }
        None => {
            *overflow_terms = overflow_terms.saturating_add(1);
            false
        }
    }
}
