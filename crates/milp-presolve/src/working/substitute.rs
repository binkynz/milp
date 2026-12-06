//! Equality pivot selection and exact row/objective variable substitution helpers.

use milp_core::domain;
use milp_core::model::column;

use crate::working::{row, strengthen};

/// Exact affine substitution formula `x = rhs + sum c_j x_j`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Formula {
    pub(crate) column: u32,
    pub(crate) rhs: i128,
    pub(crate) terms: Vec<(u32, i64)>,
}

/// Rewritten linear constraint after substituting a variable using [`Formula`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Rewritten {
    pub(crate) terms: Vec<(u32, i64)>,
    pub(crate) lower: Option<i128>,
    pub(crate) upper: Option<i128>,
    pub(crate) net_fill: i64,
}

/// Whether rewritten coefficients/sides must satisfy solver domain limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Limits {
    Enforced,
}

/// Exact substitution arithmetic on linear rows and column aggregations.
pub(crate) struct SubMath;

impl SubMath {
    /// Extracts `x_col = rhs + sum c_j x_j` from an equality row `a_col x_col + sum a_j x_j = rhs`.
    ///
    /// Divisibility is checked strictly so `a_col` divides `rhs` and every other coefficient, and
    /// integral `x_col` is never substituted with a formula containing continuous variables.
    pub(crate) fn extract_equality_formula(
        terms: &[(u32, i64)],
        lower: Option<i128>,
        upper: Option<i128>,
        column: u32,
        kinds: &[column::Integrality],
        limits: Limits,
    ) -> Option<Formula> {
        let rhs_eq = match (lower, upper) {
            (Some(lo), Some(hi)) if lo == hi => lo,
            _ => return None,
        };
        let target_kind = *kinds.get(usize::try_from(column).ok()?)?;
        let mut target_coeff: Option<i64> = None;
        for &(slot, a) in terms {
            if slot == column {
                if target_coeff.is_some() || a == 0 {
                    return None;
                }
                target_coeff = Some(a);
            }
        }
        let a_k = i128::from(target_coeff?);
        if rhs_eq % a_k != 0 {
            return None;
        }
        let rhs = rhs_eq / a_k;
        if limits == Limits::Enforced && !strengthen::side_fits(rhs) {
            return None;
        }
        let coeff_limit = domain::Coefficient::LIMIT.unsigned_abs();
        let mut sub_terms = Vec::with_capacity(terms.len().saturating_sub(1));
        for &(slot, a) in terms {
            if slot == column || a == 0 {
                continue;
            }
            let a_i128 = i128::from(a);
            if a_i128 % a_k != 0 {
                return None;
            }
            let neg_ratio = (a_i128 / a_k).checked_neg()?;
            let c_j = i64::try_from(neg_ratio).ok()?;
            if limits == Limits::Enforced && c_j.unsigned_abs() > coeff_limit {
                return None;
            }
            if target_kind == column::Integrality::Integer {
                let other_kind = *kinds.get(usize::try_from(slot).ok()?)?;
                if other_kind != column::Integrality::Integer {
                    return None;
                }
            }
            sub_terms.push((slot, c_j));
        }
        sub_terms.sort_unstable_by_key(|&(slot, _)| slot);

        Some(Formula {
            column,
            rhs,
            terms: sub_terms,
        })
    }

    /// Rewrites `row` by replacing `formula.column` with `formula.rhs + sum c_j x_j`.
    pub(crate) fn substitute_into_row(
        terms: &[(u32, i64)],
        lower: Option<i128>,
        upper: Option<i128>,
        boxes: &[domain::Bounds],
        opens: &[row::Open],
        formula: &Formula,
        limits: Limits,
    ) -> Option<Rewritten> {
        let mut target_a: Option<i64> = None;
        for &(slot, a) in terms {
            if slot == formula.column {
                target_a = Some(a);
                break;
            }
        }
        let Some(a_target) = target_a else {
            return Some(Rewritten {
                terms: terms.to_vec(),
                lower,
                upper,
                net_fill: 0,
            });
        };
        let a_i128 = i128::from(a_target);
        let shift = a_i128.checked_mul(formula.rhs)?;
        let new_lower = match lower {
            Some(lo) => Some(lo.checked_sub(shift)?),
            None => None,
        };
        let new_upper = match upper {
            Some(hi) => Some(hi.checked_sub(shift)?),
            None => None,
        };
        let mut merged: Vec<(u32, i128)> = Vec::with_capacity(terms.len() + formula.terms.len());
        for &(slot, a) in terms {
            if slot != formula.column && a != 0 {
                merged.push((slot, i128::from(a)));
            }
        }
        for &(slot, c) in &formula.terms {
            if c != 0 {
                merged.push((slot, a_i128.checked_mul(i128::from(c))?));
            }
        }
        merged.sort_unstable_by_key(|&(slot, _)| slot);
        let coeff_limit = domain::Coefficient::LIMIT.unsigned_abs();
        let mut collapsed: Vec<(u32, i64)> = Vec::with_capacity(merged.len());
        let mut extra_fixed = 0_i128;
        let mut idx = 0_usize;
        while idx < merged.len() {
            let Some(&(slot, mut sum)) = merged.get(idx) else {
                break;
            };
            idx += 1;
            while let Some(&(next_slot, coeff)) = merged.get(idx) {
                if next_slot != slot {
                    break;
                }
                sum = sum.checked_add(coeff)?;
                idx += 1;
            }
            if sum == 0 {
                continue;
            }
            let col_idx = usize::try_from(slot).ok()?;
            let bounds = *boxes.get(col_idx)?;
            let open = *opens.get(col_idx)?;
            if open.both_bounded() && bounds.is_fixed() {
                extra_fixed =
                    extra_fixed.checked_add(sum.checked_mul(i128::from(bounds.lower()))?)?;
                continue;
            }
            let coeff = i64::try_from(sum).ok()?;
            if limits == Limits::Enforced && coeff.unsigned_abs() > coeff_limit {
                return None;
            }
            collapsed.push((slot, coeff));
        }
        let final_lower = match new_lower {
            Some(lo) => Some(lo.checked_sub(extra_fixed)?),
            None => None,
        };
        let final_upper = match new_upper {
            Some(hi) => Some(hi.checked_sub(extra_fixed)?),
            None => None,
        };
        if limits == Limits::Enforced
            && (final_lower.is_some_and(|v| !strengthen::side_fits(v))
                || final_upper.is_some_and(|v| !strengthen::side_fits(v)))
        {
            return None;
        }
        let old_len = i64::try_from(terms.len()).ok()?;
        let new_len = i64::try_from(collapsed.len()).ok()?;

        Some(Rewritten {
            terms: collapsed,
            lower: final_lower,
            upper: final_upper,
            net_fill: new_len.checked_sub(old_len)?,
        })
    }

    /// Computes exact formula bounds `(min_val, max_val)` over live column boxes when finite.
    pub(crate) fn formula_span(
        formula: &Formula,
        boxes: &[domain::Bounds],
        opens: &[row::Open],
    ) -> Option<(i128, i128)> {
        let span = row::Span::over(&formula.terms, boxes, opens)?;
        if span.open() != (0, 0) {
            return None;
        }

        Some((
            formula.rhs.checked_add(span.least())?,
            formula.rhs.checked_add(span.most())?,
        ))
    }
}
