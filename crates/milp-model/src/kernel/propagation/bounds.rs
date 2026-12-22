//! Bound-literal derivation, rounding helpers, and step-outcome types for propagation.

use num_traits::ToPrimitive as _;

use milp_core::domain;
use milp_core::invariant;
use milp_core::problem::{column, constraint};
use milp_core::util;
use milp_exact::number;

use super::activity;
use crate::kernel::{model, trail};

/// Truth state of a watched clique member under the current boxes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WatchState {
    True,
    False,
    Open,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ApplyOutcome {
    Applied(usize),
    Conflict,
}

pub(super) enum StepOutcome {
    Ok(usize),
    BudgetExpired(usize),
    Conflict {
        constraint: Option<constraint::Id>,
        witness: Option<super::ConflictWitness>,
    },
    Invariant(invariant::Error),
}

impl StepOutcome {
    pub(super) const fn constraint_conflict(id: constraint::Id) -> Self {
        Self::Conflict {
            constraint: Some(id),
            witness: Some(super::ConflictWitness::Constraint { id }),
        }
    }

    pub(super) const fn implication_conflict(
        support: Option<constraint::Id>,
        edge_index: usize,
    ) -> Self {
        Self::Conflict {
            constraint: support,
            witness: Some(super::ConflictWitness::Implication { edge_index }),
        }
    }

    pub(super) const fn clique_conflict(
        support: Option<constraint::Id>,
        clique_index: usize,
    ) -> Self {
        Self::Conflict {
            constraint: support,
            witness: Some(super::ConflictWitness::Clique { clique_index }),
        }
    }
}

/// Converts an element count into clock ops, saturating on (theoretical) overflow.
pub(super) fn usize_ops(count: usize) -> u64 {
    util::sat_u64(count)
}

pub(super) fn derive_bound_literal(
    term: model::CsrTerm,
    cbox: trail::ColBox,
    act: activity::RowActivity,
    range: domain::Range,
) -> Option<trail::Literal> {
    let (lo, hi) = range.bounds();
    derive_bound_literal_checked(term, cbox, act, lo, hi)
}

#[inline]
pub(super) fn derive_bound_literal_checked(
    term: model::CsrTerm,
    cbox: trail::ColBox,
    act: activity::RowActivity,
    lo: Option<i64>,
    hi: Option<i64>,
) -> Option<trail::Literal> {
    if term.coeff == 0 {
        return None;
    }
    let (t_min, t_max) = activity::RowActivity::term_ends(term.coeff, cbox);
    let is_int = cbox.integrality == column::Integrality::Integer;
    let a = i128::from(term.coeff);

    // Derive bound from `a * x + rest >= lo`:
    if let Some(min_req) = lo
        && let Some(rest_max) = act.residual_max_from_end(t_max)
    {
        let num = i128::from(min_req).checked_sub(rest_max)?;
        if a > 0 {
            let raw = if is_int {
                div_ceil_i128(num, a)?
            } else {
                div_floor_i128(num, a)?
            };
            if let Ok(val) = i64::try_from(raw) {
                let lit = trail::Literal::lower(term.column, val);
                if accept_candidate_bound(lit, cbox) {
                    return Some(lit);
                }
            }
        } else {
            let neg_a = a.checked_neg()?;
            let neg_num = num.checked_neg()?;
            let raw = if is_int {
                div_floor_i128(neg_num, neg_a)?
            } else {
                div_ceil_i128(neg_num, neg_a)?
            };
            if let Ok(val) = i64::try_from(raw) {
                let lit = trail::Literal::upper(term.column, val);
                if accept_candidate_bound(lit, cbox) {
                    return Some(lit);
                }
            }
        }
    }

    // Derive bound from `a * x + rest <= hi`:
    if let Some(max_req) = hi
        && let Some(rest_min) = act.residual_min_from_end(t_min)
    {
        let num = i128::from(max_req).checked_sub(rest_min)?;
        if a > 0 {
            let raw = if is_int {
                div_floor_i128(num, a)?
            } else {
                div_ceil_i128(num, a)?
            };
            if let Ok(val) = i64::try_from(raw) {
                let lit = trail::Literal::upper(term.column, val);
                if accept_candidate_bound(lit, cbox) {
                    return Some(lit);
                }
            }
        } else {
            let neg_a = a.checked_neg()?;
            let neg_num = num.checked_neg()?;
            let raw = if is_int {
                div_ceil_i128(neg_num, neg_a)?
            } else {
                div_floor_i128(neg_num, neg_a)?
            };
            if let Ok(val) = i64::try_from(raw) {
                let lit = trail::Literal::lower(term.column, val);
                if accept_candidate_bound(lit, cbox) {
                    return Some(lit);
                }
            }
        }
    }

    None
}

fn accept_candidate_bound(lit: trail::Literal, cbox: trail::ColBox) -> bool {
    if lit.holds_in(cbox) {
        return false;
    }
    if cbox.integrality == column::Integrality::Integer {
        return true;
    }

    // Continuous FBBT requires meaningful relative domain reduction to avoid slow linear cycling
    // across wide continuous bounds, while always preserving initial finite bounds, fixings, and
    // immediate conflicts.
    match lit.side {
        domain::Side::Lower => {
            if let Some(hi) = cbox.upper.finite()
                && lit.value >= hi
            {
                return true;
            }
            let Some(cur_lo) = cbox.lower.finite() else {
                return true;
            };
            let gain = i128::from(lit.value).saturating_sub(i128::from(cur_lo));
            let scale = match cbox.upper.finite() {
                Some(hi) => i128::from(hi).saturating_sub(i128::from(cur_lo)),
                None => i128::from(cur_lo).abs(),
            };
            gain.saturating_mul(1_024) >= scale.max(1_024)
        }
        domain::Side::Upper => {
            if let Some(lo) = cbox.lower.finite()
                && lit.value <= lo
            {
                return true;
            }
            let Some(cur_hi) = cbox.upper.finite() else {
                return true;
            };
            let gain = i128::from(cur_hi).saturating_sub(i128::from(lit.value));
            let scale = match cbox.lower.finite() {
                Some(lo) => i128::from(cur_hi).saturating_sub(i128::from(lo)),
                None => i128::from(cur_hi).abs(),
            };
            gain.saturating_mul(1_024) >= scale.max(1_024)
        }
    }
}

#[inline]
pub(super) fn div_floor_i128(num: i128, den: i128) -> Option<i128> {
    if den <= 0 {
        return None;
    }
    if den == 1 {
        return Some(num);
    }
    if let (Ok(n), Ok(d)) = (i64::try_from(num), i64::try_from(den)) {
        let q = n / d;
        let r = n % d;
        return Some(i128::from(if r < 0 { q - 1 } else { q }));
    }

    Some(num.div_euclid(den))
}

#[inline]
pub(super) fn div_ceil_i128(num: i128, den: i128) -> Option<i128> {
    if den <= 0 {
        return None;
    }
    if den == 1 {
        return Some(num);
    }
    if let (Ok(n), Ok(d)) = (i64::try_from(num), i64::try_from(den)) {
        let q = n / d;
        let r = n % d;
        return Some(i128::from(if r > 0 { q + 1 } else { q }));
    }
    let q = num.div_euclid(den);
    let r = num.rem_euclid(den);
    if r == 0 { Some(q) } else { q.checked_add(1) }
}

pub(super) fn cutoff_activity_limits(
    cutoff: &number::Rational,
    offset: i128,
    prune_ties: bool,
) -> Option<(i128, i128)> {
    let (floor_inc, ceil_inc) = match cutoff.as_i128() {
        Some(whole) => (whole, whole),
        None => {
            let br = cutoff.to_big_rational();
            let fl = br.floor().to_integer().to_i128()?;
            let ce = br.ceil().to_integer().to_i128()?;
            (fl, ce)
        }
    };
    let int_global = if prune_ties {
        ceil_inc.checked_sub(1)?
    } else {
        floor_inc
    };
    let int_rhs = int_global.checked_sub(offset)?;
    let cont_rhs = ceil_inc.checked_sub(offset)?;

    Some((int_rhs, cont_rhs))
}

pub(super) fn derive_upper_cutoff_literal(
    term: model::CsrTerm,
    cbox: trail::ColBox,
    act: activity::RowActivity,
    rhs: i128,
) -> Option<trail::Literal> {
    if term.coeff == 0 {
        return None;
    }
    let rest_min = act.residual_min(term.coeff, cbox)?;
    let num = rhs.checked_sub(rest_min)?;
    let is_int = cbox.integrality == column::Integrality::Integer;
    let a = i128::from(term.coeff);

    let lit = if a > 0 {
        let raw = if is_int {
            div_floor_i128(num, a)?
        } else {
            div_ceil_i128(num, a)?
        };
        let val = i64::try_from(raw).ok()?;
        trail::Literal::upper(term.column, val)
    } else {
        let neg_a = a.checked_neg()?;
        let neg_num = num.checked_neg()?;
        let raw = if is_int {
            div_ceil_i128(neg_num, neg_a)?
        } else {
            div_floor_i128(neg_num, neg_a)?
        };
        let val = i64::try_from(raw).ok()?;
        trail::Literal::lower(term.column, val)
    };

    accept_candidate_bound(lit, cbox).then_some(lit)
}
