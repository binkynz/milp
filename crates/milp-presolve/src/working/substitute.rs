//! Equality pivot selection and exact row/objective variable substitution helpers.

use milp_core::domain;
use milp_core::model::column;

use crate::working::{row, strengthen};

/// Maximum denominator permitted for non-unit continuous equality pivots.
pub(crate) const MAX_PIVOT_DENOM: i64 = 64;

/// Exact affine substitution formula `denom * x = rhs + sum c_j x_j` with `denom >= 1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Formula {
    pub(crate) column: u32,
    pub(crate) denom: i64,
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

/// Direction a continuous pivot moves when tightening a one-sided inequality slack to zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FoldDirection {
    Increase,
    Decrease,
}

/// Exact substitution arithmetic on linear rows and column aggregations.
pub(crate) struct SubMath;

impl SubMath {
    /// Extracts `denom * x_col = rhs + sum c_j x_j` (`denom >= 1`) from an equality row
    /// `a_col x_col + sum a_j x_j = rhs`.
    ///
    /// Exact GCD reduction puts `(denom, rhs, c_j)` into lowest terms. Integral columns require
    /// `denom == 1` and all formula variables integral; continuous columns allow bounded `denom > 1`
    /// up to `MAX_PIVOT_DENOM` when limits are enforced.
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
        let (denom_raw, rhs_num, negate_others) = if a_k > 0 {
            (a_k.unsigned_abs(), rhs_eq, true)
        } else {
            (a_k.unsigned_abs(), rhs_eq.checked_neg()?, false)
        };
        let mut g = strengthen::RowMath::gcd_u128(denom_raw, rhs_num.unsigned_abs());
        for &(slot, a) in terms {
            if slot == column || a == 0 {
                continue;
            }
            g = strengthen::RowMath::gcd_u128(g, u128::from(a.unsigned_abs()));
        }
        if g == 0 {
            return None;
        }
        let g_i128 = i128::try_from(g).ok()?;
        let denom = i64::try_from(denom_raw / g).ok().filter(|&d| d >= 1)?;
        if denom > 1
            && (target_kind != column::Integrality::Continuous
                || (limits == Limits::Enforced && denom > MAX_PIVOT_DENOM))
        {
            return None;
        }
        let rhs = rhs_num / g_i128;
        if limits == Limits::Enforced && !strengthen::side_fits(rhs) {
            return None;
        }
        let coeff_limit = domain::Coefficient::LIMIT.unsigned_abs();
        let mut sub_terms = Vec::with_capacity(terms.len().saturating_sub(1));
        for &(slot, a) in terms {
            if slot == column || a == 0 {
                continue;
            }
            let a_num = if negate_others {
                i128::from(a).checked_neg()?
            } else {
                i128::from(a)
            };
            let c_j = i64::try_from(a_num / g_i128).ok()?;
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
            denom,
            rhs,
            terms: sub_terms,
        })
    }

    /// Rewrites `row` by replacing `formula.column` with `(formula.rhs + sum c_j x_j) / formula.denom`,
    /// scaling existing terms and sides by `formula.denom / gcd(|a_target|, formula.denom)`.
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
        let Some(a_target) = target_a.filter(|&a| a != 0) else {
            return Some(Rewritten {
                terms: terms.to_vec(),
                lower,
                upper,
                net_fill: 0,
            });
        };
        if formula.denom <= 0 {
            return None;
        }
        let g = strengthen::RowMath::gcd_u128(
            u128::from(a_target.unsigned_abs()),
            u128::from(formula.denom.unsigned_abs()),
        );
        let g_i128 = i128::try_from(g).ok()?;
        let row_mult = i128::from(formula.denom) / g_i128;
        let sub_mult = i128::from(a_target) / g_i128;
        let shift = sub_mult.checked_mul(formula.rhs)?;
        let new_lower = match lower {
            Some(lo) => Some(lo.checked_mul(row_mult)?.checked_sub(shift)?),
            None => None,
        };
        let new_upper = match upper {
            Some(hi) => Some(hi.checked_mul(row_mult)?.checked_sub(shift)?),
            None => None,
        };
        let mut merged: Vec<(u32, i128)> = Vec::with_capacity(terms.len() + formula.terms.len());
        for &(slot, a) in terms {
            if slot != formula.column && a != 0 {
                merged.push((slot, i128::from(a).checked_mul(row_mult)?));
            }
        }
        for &(slot, c) in &formula.terms {
            if c != 0 {
                merged.push((slot, sub_mult.checked_mul(i128::from(c))?));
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

    /// Computes exact numerator bounds `(num_min, num_max)` for `denom * x_k` over live column
    /// boxes when finite.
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

    /// Returns `true` when `formula` (possibly assisted by `witnesses`) implies `[lower, upper]`
    /// for `formula.column` under active bounds.
    pub(crate) fn is_implied_free_with_witness<'a, I>(
        formula: &Formula,
        bounds: domain::Bounds,
        open: row::Open,
        boxes: &[domain::Bounds],
        opens: &[row::Open],
        witnesses: I,
    ) -> bool
    where
        I: IntoIterator<Item = &'a row::Row>,
    {
        let mut lo_ok = open.is_lower_open();
        let mut hi_ok = open.is_upper_open();
        if lo_ok && hi_ok {
            return true;
        }
        let denom = i128::from(formula.denom);
        if let Some((num_min, num_max)) = Self::formula_span(formula, boxes, opens) {
            if !lo_ok
                && i128::from(bounds.lower())
                    .checked_mul(denom)
                    .is_some_and(|scaled_lo| num_min >= scaled_lo)
            {
                lo_ok = true;
            }
            if !hi_ok
                && i128::from(bounds.upper())
                    .checked_mul(denom)
                    .is_some_and(|scaled_hi| num_max <= scaled_hi)
            {
                hi_ok = true;
            }
        }
        if lo_ok && hi_ok {
            return true;
        }

        for witness in witnesses {
            if !lo_ok
                && Self::row_implies_column_side(
                    witness,
                    formula.column,
                    domain::Side::Lower,
                    bounds.lower(),
                    boxes,
                    opens,
                )
            {
                lo_ok = true;
            }
            if !hi_ok
                && Self::row_implies_column_side(
                    witness,
                    formula.column,
                    domain::Side::Upper,
                    bounds.upper(),
                    boxes,
                    opens,
                )
            {
                hi_ok = true;
            }
            if lo_ok && hi_ok {
                return true;
            }
        }

        false
    }

    /// Returns `true` when `listed` (`Live && Open`) alone implies `x_{col_slot} >= bound` (`Lower`)
    /// or `x_{col_slot} <= bound` (`Upper`) over active column boxes.
    pub(crate) fn row_implies_column_side(
        listed: &row::Row,
        col_slot: u32,
        side: domain::Side,
        bound: i64,
        boxes: &[domain::Bounds],
        opens: &[row::Open],
    ) -> bool {
        if listed.liveness() != row::Liveness::Live || listed.guard() != row::Guard::Open {
            return false;
        }
        let mut target_coeff: Option<i64> = None;
        let mut rest_min = 0_i128;
        let mut rest_max = 0_i128;
        let mut open_min = 0_u32;
        let mut open_max = 0_u32;

        for &(slot, coeff) in listed.terms() {
            if slot == col_slot {
                if target_coeff.is_some() || coeff == 0 {
                    return false;
                }
                target_coeff = Some(coeff);
                continue;
            }
            if coeff == 0 {
                continue;
            }
            let Ok(idx) = usize::try_from(slot) else {
                return false;
            };
            let (Some(&b), Some(&o)) = (boxes.get(idx), opens.get(idx)) else {
                return false;
            };
            let a = i128::from(coeff);
            if coeff > 0 {
                if o.is_lower_open() {
                    open_min = open_min.saturating_add(1);
                } else {
                    let Some(next) = a
                        .checked_mul(i128::from(b.lower()))
                        .and_then(|v| rest_min.checked_add(v))
                    else {
                        return false;
                    };
                    rest_min = next;
                }
                if o.is_upper_open() {
                    open_max = open_max.saturating_add(1);
                } else {
                    let Some(next) = a
                        .checked_mul(i128::from(b.upper()))
                        .and_then(|v| rest_max.checked_add(v))
                    else {
                        return false;
                    };
                    rest_max = next;
                }
            } else {
                if o.is_upper_open() {
                    open_min = open_min.saturating_add(1);
                } else {
                    let Some(next) = a
                        .checked_mul(i128::from(b.upper()))
                        .and_then(|v| rest_min.checked_add(v))
                    else {
                        return false;
                    };
                    rest_min = next;
                }
                if o.is_lower_open() {
                    open_max = open_max.saturating_add(1);
                } else {
                    let Some(next) = a
                        .checked_mul(i128::from(b.lower()))
                        .and_then(|v| rest_max.checked_add(v))
                    else {
                        return false;
                    };
                    rest_max = next;
                }
            }
        }

        let Some(a_k) = target_coeff.map(i128::from) else {
            return false;
        };
        let bound_i128 = i128::from(bound);
        match side {
            domain::Side::Lower => {
                if a_k > 0 {
                    open_max == 0
                        && listed.lower().is_some_and(|l| {
                            l.checked_sub(rest_max)
                                .zip(a_k.checked_mul(bound_i128))
                                .is_some_and(|(lhs, rhs)| lhs >= rhs)
                        })
                } else {
                    open_min == 0
                        && listed.upper().is_some_and(|u| {
                            rest_min
                                .checked_sub(u)
                                .zip(
                                    a_k.checked_neg()
                                        .and_then(|abs_a| abs_a.checked_mul(bound_i128)),
                                )
                                .is_some_and(|(lhs, rhs)| lhs >= rhs)
                        })
                }
            }
            domain::Side::Upper => {
                if a_k > 0 {
                    open_min == 0
                        && listed.upper().is_some_and(|u| {
                            u.checked_sub(rest_min)
                                .zip(a_k.checked_mul(bound_i128))
                                .is_some_and(|(lhs, rhs)| lhs <= rhs)
                        })
                } else {
                    open_max == 0
                        && listed.lower().is_some_and(|l| {
                            rest_max
                                .checked_sub(l)
                                .zip(
                                    a_k.checked_neg()
                                        .and_then(|abs_a| abs_a.checked_mul(bound_i128)),
                                )
                                .is_some_and(|(lhs, rhs)| lhs <= rhs)
                        })
                }
            }
        }
    }

    /// Returns `(rhs, dir)` when `(lower, upper)` is a strictly one-sided inequality and
    /// `def_coeff != 0`, where moving the pivot column in `dir` drives the slack toward zero.
    pub(crate) fn fold_direction(
        def_coeff: i64,
        lower: Option<i128>,
        upper: Option<i128>,
    ) -> Option<(i128, FoldDirection)> {
        if def_coeff == 0 {
            return None;
        }
        match (lower, upper) {
            (None, Some(hi)) => Some((
                hi,
                if def_coeff > 0 {
                    FoldDirection::Increase
                } else {
                    FoldDirection::Decrease
                },
            )),
            (Some(lo), None) => Some((
                lo,
                if def_coeff > 0 {
                    FoldDirection::Decrease
                } else {
                    FoldDirection::Increase
                },
            )),
            _ => None,
        }
    }

    /// Returns `true` when `other` imposes a finite lock opposing movement of the pivot column in `dir`.
    pub(crate) fn row_blocks_fold(other: &row::Row, other_coeff: i64, dir: FoldDirection) -> bool {
        match dir {
            FoldDirection::Increase => {
                (other_coeff > 0 && other.upper().is_some())
                    || (other_coeff < 0 && other.lower().is_some())
            }
            FoldDirection::Decrease => {
                (other_coeff > 0 && other.lower().is_some())
                    || (other_coeff < 0 && other.upper().is_some())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::model::column;

    use crate::working::{row, substitute};

    #[test]
    fn non_unit_extraction_and_row_substitution_enforces_integrality_denom_and_limits() {
        let terms = vec![(0_u32, 4_i64), (1_u32, 6_i64)];
        let eq = Some(10_i128);

        let cont_kinds = [
            column::Integrality::Continuous,
            column::Integrality::Integer,
        ];
        let formula = substitute::SubMath::extract_equality_formula(
            &terms,
            eq,
            eq,
            0,
            &cont_kinds,
            substitute::Limits::Enforced,
        )
        .expect("GCD-reduced continuous denominator 2 should extract");
        assert_eq!(formula.denom, 2);
        assert_eq!(formula.rhs, 5);
        assert_eq!(formula.terms, vec![(1_u32, -3)]);

        let int_kinds = [column::Integrality::Integer, column::Integrality::Integer];
        assert!(
            substitute::SubMath::extract_equality_formula(
                &terms,
                eq,
                eq,
                0,
                &int_kinds,
                substitute::Limits::Enforced,
            )
            .is_none(),
            "integer pivot must require denom == 1"
        );

        let unit_eq_terms = vec![(0_u32, 2_i64), (1_u32, 4_i64)];
        let unit_int = substitute::SubMath::extract_equality_formula(
            &unit_eq_terms,
            Some(6),
            Some(6),
            0,
            &int_kinds,
            substitute::Limits::Enforced,
        )
        .expect("divisible integer pivot reduces to denom == 1");
        assert_eq!(unit_int.denom, 1);
        assert_eq!(unit_int.rhs, 3);
        assert_eq!(unit_int.terms, vec![(1_u32, -2)]);

        let too_large = vec![(0_u32, substitute::MAX_PIVOT_DENOM + 1), (1_u32, 1)];
        assert!(
            substitute::SubMath::extract_equality_formula(
                &too_large,
                Some(1),
                Some(1),
                0,
                &cont_kinds,
                substitute::Limits::Enforced,
            )
            .is_none(),
            "denominator above MAX_PIVOT_DENOM must be rejected"
        );

        let target_row = vec![(0_u32, 3_i64), (2_u32, 4_i64)];
        let boxes = vec![
            domain::Bounds::new(-10, 10).unwrap(),
            domain::Bounds::new(0, 5).unwrap(),
            domain::Bounds::new(0, 5).unwrap(),
        ];
        let opens = vec![row::Open::new(row::SideFreedom::Bounded, row::SideFreedom::Bounded,); 3];
        let rewritten = substitute::SubMath::substitute_into_row(
            &target_row,
            Some(1),
            Some(10),
            &boxes,
            &opens,
            &formula,
            substitute::Limits::Enforced,
        )
        .expect("rewriting 3*c + 4*y in [1, 10] with 2*c = 5 - 3*x");
        // 2*(3*c + 4*y) = 3*(5 - 3*x) + 8*y = 15 - 9*x + 8*y in [2, 20] => [-13, 5].
        assert_eq!(rewritten.terms, vec![(1_u32, -9), (2_u32, 8)]);
        assert_eq!(rewritten.lower, Some(-13));
        assert_eq!(rewritten.upper, Some(5));

        let huge_terms = vec![(0_u32, 1_i64), (2_u32, domain::Coefficient::LIMIT)];
        assert!(
            substitute::SubMath::substitute_into_row(
                &huge_terms,
                Some(0),
                Some(0),
                &boxes,
                &opens,
                &formula,
                substitute::Limits::Enforced,
            )
            .is_none(),
            "coefficient growth past Coefficient::LIMIT must be rejected"
        );
    }
}
