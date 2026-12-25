//! Exact `i128` row arithmetic: GCD scaling, implied bounds, and integer coefficient tightening.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed
//!   integer programming problems. ORSA Journal on Computing 6(4):445-454.

use milp_core::{domain, problem, util};
use milp_exact::integer;

use super as math;

/// Output of one GCD scaling normalization pass over a row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScaleResult {
    /// Row GCD is 1 or row cannot be divided losslessly.
    Unchanged,
    /// Terms and sides cleanly divided by `gcd > 1`.
    Scaled {
        /// Exact divided `(slot, coeff)` terms.
        terms: Vec<(u32, i64)>,
        /// Updated exact lower side.
        lower: Option<i128>,
        /// Updated exact upper side.
        upper: Option<i128>,
        /// GCD divisor applied.
        gcd: u64,
    },
    /// Fixed terms satisfy the row tautologically.
    Tautological,
    /// Fixed terms violate `[lower, upper]`.
    Infeasible,
    /// Arithmetic or limit boundary prevents scaling cleanly.
    Invalid,
}

/// Exact bound implied on one column from row activity slack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImpliedBound {
    /// Target column slot.
    pub col: u32,
    /// Bound side implied (`Lower` or `Upper`).
    pub side: domain::Side,
    /// Tightened exact integer bound value.
    pub value: i64,
}

/// Intermediate state emitted by integer coefficient tightening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TightenStep {
    /// Updated smaller-magnitude coefficient.
    pub new_coeff: i64,
    /// Updated lower side.
    pub next_lower: Option<i128>,
    /// Updated upper side.
    pub next_upper: Option<i128>,
}

/// Folded row sides `(lower, upper)` after removing fixed variable sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FoldedSides {
    /// Residual lower limit.
    lower: Option<i128>,
    /// Residual upper limit.
    upper: Option<i128>,
}

/// Namespace of exact rational-free `i128` row arithmetic operations.
pub struct RowMath;

/// Borrowed view of column domain slices needed by exact row propagation.
#[derive(Clone, Copy, Debug)]
pub struct ColumnDomains<'a> {
    /// Column bounds.
    pub boxes: &'a [domain::Bounds],
    /// math::Open-infinity descriptors per column.
    pub opens: &'a [math::Open],
    /// Column integrality specifications.
    pub kinds: &'a [problem::column::Integrality],
}

impl RowMath {
    /// Exact integer floor `floor(numerator / denominator)` for `denominator != 0`.
    #[must_use]
    pub fn floor_div(numerator: i128, denominator: i128) -> Option<i128> {
        util::floor_div_i128(numerator, denominator)
    }

    /// Exact integer ceiling `ceil(numerator / denominator)` for `denominator != 0`.
    #[must_use]
    pub fn ceil_div(numerator: i128, denominator: i128) -> Option<i128> {
        util::ceil_div_i128(numerator, denominator)
    }

    /// Returns true if column `idx` is an integer with `[l, l + 1]` unit domain.
    #[must_use]
    pub fn is_unit_span_integer(
        idx: usize,
        boxes: &[domain::Bounds],
        opens: &[math::Open],
        kinds: &[problem::column::Integrality],
    ) -> bool {
        let (Some(&bounds), Some(&open), Some(&kind)) =
            (boxes.get(idx), opens.get(idx), kinds.get(idx))
        else {
            return false;
        };

        matches!(kind, problem::column::Integrality::Integer)
            && open.both_bounded()
            && bounds.lower().checked_add(1) == Some(bounds.upper())
    }

    /// Divides an all-integer row by `gcd(|a_j|)` (tightening integer sides via
    /// ceil/floor), or divides mixed rows when `gcd` divides every finite side evenly.
    #[must_use]
    pub fn scale_row(
        terms: &[(u32, i64)],
        lower: Option<i128>,
        upper: Option<i128>,
        boxes: &[domain::Bounds],
        opens: &[math::Open],
        kinds: &[problem::column::Integrality],
    ) -> ScaleResult {
        if terms.is_empty() {
            return ScaleResult::Unchanged;
        }
        let mut g = 0_u64;
        let mut unfixed_count = 0_usize;
        let mut all_integral = true;
        let mut fixed_sum: Option<i128> = Some(0_i128);

        for &(slot, coeff) in terms {
            let Ok(idx) = usize::try_from(slot) else {
                return ScaleResult::Invalid;
            };
            let (Some(&bounds), Some(&open), Some(&kind)) =
                (boxes.get(idx), opens.get(idx), kinds.get(idx))
            else {
                return ScaleResult::Invalid;
            };
            if coeff == 0 {
                continue;
            }
            if open.both_bounded() && bounds.is_fixed() {
                fixed_sum = fixed_sum.and_then(|sum| {
                    sum.checked_add(i128::from(coeff).checked_mul(i128::from(bounds.lower()))?)
                });
                continue;
            }
            if !matches!(kind, problem::column::Integrality::Integer) {
                all_integral = false;
            }
            unfixed_count = unfixed_count.saturating_add(1);
            if g != 1 {
                g = integer::gcd_u64(g, coeff.unsigned_abs());
            }
        }

        if unfixed_count == 0 {
            let Some(folded) = fold_sides_from_sum(fixed_sum, lower, upper) else {
                return ScaleResult::Invalid;
            };
            if folded.lower.is_some_and(|lo| lo > 0) || folded.upper.is_some_and(|hi| hi < 0) {
                return ScaleResult::Infeasible;
            }
            return ScaleResult::Tautological;
        }
        if g <= 1 {
            return ScaleResult::Unchanged;
        }

        let d_i128 = i128::from(g);
        let Some(folded) = fold_sides_from_sum(fixed_sum, lower, upper) else {
            return ScaleResult::Invalid;
        };
        if !all_integral
            && (folded.lower.is_some_and(|lo| lo % d_i128 != 0)
                || folded.upper.is_some_and(|hi| hi % d_i128 != 0))
        {
            return ScaleResult::Unchanged;
        }

        let new_lower = match folded.lower {
            Some(v) => match Self::ceil_div(v, d_i128) {
                Some(d) => Some(d),
                None => return ScaleResult::Invalid,
            },
            None => None,
        };
        let new_upper = match folded.upper {
            Some(v) => match Self::floor_div(v, d_i128) {
                Some(d) => Some(d),
                None => return ScaleResult::Invalid,
            },
            None => None,
        };
        if let (Some(lo), Some(hi)) = (new_lower, new_upper)
            && lo > hi
        {
            return ScaleResult::Infeasible;
        }
        if new_lower.is_some_and(|v| !math::side_fits(v))
            || new_upper.is_some_and(|v| !math::side_fits(v))
        {
            return ScaleResult::Invalid;
        }

        let mut scaled = Vec::with_capacity(unfixed_count);
        for &(slot, coeff) in terms {
            if coeff == 0 {
                continue;
            }
            let Ok(idx) = usize::try_from(slot) else {
                return ScaleResult::Invalid;
            };
            let (Some(&bounds), Some(&open)) = (boxes.get(idx), opens.get(idx)) else {
                return ScaleResult::Invalid;
            };
            if open.both_bounded() && bounds.is_fixed() {
                continue;
            }
            let Ok(new_c) = i64::try_from(i128::from(coeff) / d_i128) else {
                return ScaleResult::Invalid;
            };
            scaled.push((slot, new_c));
        }

        ScaleResult::Scaled {
            terms: scaled,
            lower: new_lower,
            upper: new_upper,
            gcd: g,
        }
    }

    /// Exact integer rounding of `numerator / denominator` for `side` under column `kind`.
    ///
    /// Integer columns apply tight inner rounding (`floor` for upper, `ceil` for lower);
    /// continuous columns apply conservative outer rounding (`ceil` for upper, `floor` for lower)
    /// so every feasible fractional assignment remains inside the integer domain box.
    #[must_use]
    pub fn round_implied_div(
        numerator: i128,
        denominator: i128,
        kind: problem::column::Integrality,
        side: domain::Side,
    ) -> Option<i128> {
        match (kind, side) {
            (problem::column::Integrality::Integer, domain::Side::Upper)
            | (problem::column::Integrality::Continuous, domain::Side::Lower) => {
                Self::floor_div(numerator, denominator)
            }
            (problem::column::Integrality::Integer, domain::Side::Lower)
            | (problem::column::Integrality::Continuous, domain::Side::Upper) => {
                Self::ceil_div(numerator, denominator)
            }
        }
    }

    /// Derives exact implied column bounds over a row given its current `span`.
    pub fn collect_implied_bounds(
        terms: &[(u32, i64)],
        lower: Option<i128>,
        upper: Option<i128>,
        span: math::Span,
        cols: ColumnDomains<'_>,
        out: &mut Vec<ImpliedBound>,
    ) {
        let (boxes, opens, kinds) = (cols.boxes, cols.opens, cols.kinds);
        out.clear();
        for &(slot, a) in terms {
            if a == 0 {
                continue;
            }
            let Ok(idx) = usize::try_from(slot) else {
                continue;
            };
            let (Some(&bounds), Some(&open), Some(&kind)) =
                (boxes.get(idx), opens.get(idx), kinds.get(idx))
            else {
                continue;
            };
            if open.both_bounded() && bounds.is_fixed() {
                continue;
            }
            let coeff = i128::from(a);

            if let Some(u) = upper {
                if a > 0 && (span.open_least == 0 || (span.open_least == 1 && open.lower_open)) {
                    let min_rest = if open.lower_open {
                        span.least
                    } else {
                        let Some(diff) = coeff
                            .checked_mul(i128::from(bounds.lower()))
                            .and_then(|c| span.least.checked_sub(c))
                        else {
                            continue;
                        };
                        diff
                    };
                    if let Some(rem) = u.checked_sub(min_rest)
                        && let Some(clamped) = clamp_implied_endpoint(
                            rem,
                            coeff,
                            kind,
                            domain::Side::Upper,
                            bounds,
                            open,
                        )
                    {
                        out.push(ImpliedBound {
                            col: slot,
                            side: domain::Side::Upper,
                            value: clamped,
                        });
                    }
                } else if a < 0
                    && (span.open_least == 0 || (span.open_least == 1 && open.upper_open))
                {
                    let min_rest = if open.upper_open {
                        span.least
                    } else {
                        let Some(diff) = coeff
                            .checked_mul(i128::from(bounds.upper()))
                            .and_then(|c| span.least.checked_sub(c))
                        else {
                            continue;
                        };
                        diff
                    };
                    if let Some(rem) = u.checked_sub(min_rest)
                        && let Some(clamped) = clamp_implied_endpoint(
                            rem,
                            coeff,
                            kind,
                            domain::Side::Lower,
                            bounds,
                            open,
                        )
                    {
                        out.push(ImpliedBound {
                            col: slot,
                            side: domain::Side::Lower,
                            value: clamped,
                        });
                    }
                }
            }

            if let Some(l) = lower {
                if a > 0 && (span.open_most == 0 || (span.open_most == 1 && open.upper_open)) {
                    let max_rest = if open.upper_open {
                        span.most
                    } else {
                        let Some(diff) = coeff
                            .checked_mul(i128::from(bounds.upper()))
                            .and_then(|c| span.most.checked_sub(c))
                        else {
                            continue;
                        };
                        diff
                    };
                    if let Some(rem) = l.checked_sub(max_rest)
                        && let Some(clamped) = clamp_implied_endpoint(
                            rem,
                            coeff,
                            kind,
                            domain::Side::Lower,
                            bounds,
                            open,
                        )
                    {
                        out.push(ImpliedBound {
                            col: slot,
                            side: domain::Side::Lower,
                            value: clamped,
                        });
                    }
                } else if a < 0 && (span.open_most == 0 || (span.open_most == 1 && open.lower_open))
                {
                    let max_rest = if open.lower_open {
                        span.most
                    } else {
                        let Some(diff) = coeff
                            .checked_mul(i128::from(bounds.lower()))
                            .and_then(|c| span.most.checked_sub(c))
                        else {
                            continue;
                        };
                        diff
                    };
                    if let Some(rem) = l.checked_sub(max_rest)
                        && let Some(clamped) = clamp_implied_endpoint(
                            rem,
                            coeff,
                            kind,
                            domain::Side::Upper,
                            bounds,
                            open,
                        )
                    {
                        out.push(ImpliedBound {
                            col: slot,
                            side: domain::Side::Upper,
                            value: clamped,
                        });
                    }
                }
            }
        }
    }

    /// Computes exact general-integer coefficient reduction `(new_coeff, new_lo, new_hi)`.
    ///
    /// For a one-sided row containing an integer variable `x` whose binding endpoint (`upper`
    /// when `a > 0` on `<=` or `a < 0` on `>=`; `lower` otherwise) is finite and closed, reduces
    /// `|a|` by `d = min(slack, |a| - 1)` and shifts the active row side by `d * endpoint`
    /// whenever the residual activity with `x` backed off one integer step strictly satisfies
    /// the row.
    #[must_use]
    pub fn try_step_int_tighten(
        (cur_lower, cur_upper): (Option<i128>, Option<i128>),
        span: math::Span,
        col_bounds: domain::Bounds,
        col_open: math::Open,
        a: i64,
    ) -> Option<TightenStep> {
        if a == 0 || (col_open.both_bounded() && col_bounds.is_fixed()) {
            return None;
        }
        let (m_slack, endpoint) = match (cur_lower, cur_upper) {
            (None, Some(_)) if span.open_most == 0 => {
                if a > 0 {
                    if col_open.upper_open {
                        return None;
                    }
                    (
                        span.most.checked_sub(i128::from(a))?,
                        i128::from(col_bounds.upper()),
                    )
                } else {
                    if col_open.lower_open {
                        return None;
                    }
                    (
                        span.most.checked_add(i128::from(a))?,
                        i128::from(col_bounds.lower()),
                    )
                }
            }
            (Some(_), None) if span.open_least == 0 => {
                if a < 0 {
                    if col_open.upper_open {
                        return None;
                    }
                    (
                        span.least.checked_sub(i128::from(a))?,
                        i128::from(col_bounds.upper()),
                    )
                } else {
                    if col_open.lower_open {
                        return None;
                    }
                    (
                        span.least.checked_add(i128::from(a))?,
                        i128::from(col_bounds.lower()),
                    )
                }
            }
            _ => return None,
        };

        apply_tighten_with_slack((cur_lower, cur_upper), m_slack, endpoint, a)
    }

    /// Computes exact unit-span coefficient reduction `(new_coeff, new_lo, new_hi)`.
    ///
    /// Applies Savelsbergh's coefficient tightening identity on integer variables with `[l, l+1]`
    /// inside a one-sided row whenever the slack of forcing the variable to its active endpoint
    /// is smaller than `|a|`.
    #[must_use]
    pub fn try_step_unit_span_tighten(
        (cur_lower, cur_upper): (Option<i128>, Option<i128>),
        span: math::Span,
        col_lower: i64,
        a: i64,
    ) -> Option<TightenStep> {
        let m_slack = match (cur_lower, cur_upper) {
            (None, Some(_)) if span.open_most == 0 => {
                if a > 0 {
                    span.most.checked_sub(i128::from(a))?
                } else {
                    span.most.checked_add(i128::from(a))?
                }
            }
            (Some(_), None) if span.open_least == 0 => {
                if a < 0 {
                    span.least.checked_sub(i128::from(a))?
                } else {
                    span.least.checked_add(i128::from(a))?
                }
            }
            _ => return None,
        };

        Self::try_step_unit_span_tighten_with_slack((cur_lower, cur_upper), m_slack, col_lower, a)
    }

    /// Applies Savelsbergh's coefficient tightening identity given precomputed residual slack
    /// `m_slack` (excluding the target term's active endpoint contribution).
    #[must_use]
    pub fn try_step_unit_span_tighten_with_slack(
        (cur_lower, cur_upper): (Option<i128>, Option<i128>),
        m_slack: i128,
        col_lower: i64,
        a: i64,
    ) -> Option<TightenStep> {
        let l = i128::from(col_lower);
        let endpoint = match (cur_lower, cur_upper) {
            (None, Some(_)) if a > 0 => l.checked_add(1)?,
            (None, Some(_)) => l,
            (Some(_), None) if a < 0 => l.checked_add(1)?,
            (Some(_), None) => l,
            _ => return None,
        };
        apply_tighten_with_slack((cur_lower, cur_upper), m_slack, endpoint, a)
    }
}

fn apply_tighten_with_slack(
    (cur_lower, cur_upper): (Option<i128>, Option<i128>),
    m_slack: i128,
    endpoint: i128,
    a: i64,
) -> Option<TightenStep> {
    if a == 0 {
        return None;
    }
    let abs_a = i128::from(a).abs();
    if abs_a <= 1 {
        return None;
    }

    match (cur_lower, cur_upper) {
        (None, Some(u)) => {
            if m_slack >= u {
                return None;
            }
            let d = u.checked_sub(m_slack)?.min(abs_a.checked_sub(1)?);
            if d <= 0 {
                return None;
            }
            let shift = d.checked_mul(endpoint)?;
            let (new_a, new_u) = if a > 0 {
                (
                    i64::try_from(i128::from(a).checked_sub(d)?).ok()?,
                    u.checked_sub(shift)?,
                )
            } else {
                (
                    i64::try_from(i128::from(a).checked_add(d)?).ok()?,
                    u.checked_add(shift)?,
                )
            };
            if new_a == 0 || !math::side_fits(new_u) {
                return None;
            }

            Some(TightenStep {
                new_coeff: new_a,
                next_lower: None,
                next_upper: Some(new_u),
            })
        }
        (Some(lo), None) => {
            if m_slack <= lo {
                return None;
            }
            let d = m_slack.checked_sub(lo)?.min(abs_a.checked_sub(1)?);
            if d <= 0 {
                return None;
            }
            let shift = d.checked_mul(endpoint)?;
            let (new_a, new_l) = if a < 0 {
                (
                    i64::try_from(i128::from(a).checked_add(d)?).ok()?,
                    lo.checked_add(shift)?,
                )
            } else {
                (
                    i64::try_from(i128::from(a).checked_sub(d)?).ok()?,
                    lo.checked_sub(shift)?,
                )
            };
            if new_a == 0 || !math::side_fits(new_l) {
                return None;
            }

            Some(TightenStep {
                new_coeff: new_a,
                next_lower: Some(new_l),
                next_upper: None,
            })
        }
        _ => None,
    }
}

fn fold_sides_from_sum(
    fixed_sum: Option<i128>,
    lower: Option<i128>,
    upper: Option<i128>,
) -> Option<FoldedSides> {
    let fixed = fixed_sum?;
    let folded_lower = match lower {
        Some(lo) => Some(lo.checked_sub(fixed)?),
        None => None,
    };
    let folded_upper = match upper {
        Some(hi) => Some(hi.checked_sub(fixed)?),
        None => None,
    };

    Some(FoldedSides {
        lower: folded_lower,
        upper: folded_upper,
    })
}

fn clamp_implied_endpoint(
    rem: i128,
    coeff: i128,
    kind: problem::column::Integrality,
    side: domain::Side,
    cur: domain::Bounds,
    open: math::Open,
) -> Option<i64> {
    let raw = RowMath::round_implied_div(rem, coeff, kind, side)?;
    let val = i64::try_from(raw).ok()?;
    if !domain::Bounds::admits(i128::from(val)) {
        return None;
    }
    match side {
        domain::Side::Lower => (open.lower_open || val > cur.lower()).then_some(val),
        domain::Side::Upper => (open.upper_open || val < cur.upper()).then_some(val),
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{domain, problem};

    use crate::math;

    #[test]
    fn scale_row_handles_gcd_one_scaled_fixed_mixed_and_invalid() {
        let open = math::Open::default();
        let boxes = [
            domain::Bounds::new(0, 10).unwrap(),
            domain::Bounds::new(0, 10).unwrap(),
            domain::Bounds::new(3, 3).unwrap(),
            domain::Bounds::new(domain::BOUND_LIMIT, domain::BOUND_LIMIT).unwrap(),
        ];
        let opens = [open, open, open, open];
        let int_kinds = [
            problem::column::Integrality::Integer,
            problem::column::Integrality::Integer,
            problem::column::Integrality::Integer,
            problem::column::Integrality::Integer,
        ];
        let mixed_kinds = [
            problem::column::Integrality::Integer,
            problem::column::Integrality::Continuous,
            problem::column::Integrality::Integer,
            problem::column::Integrality::Integer,
        ];

        assert_eq!(
            super::RowMath::scale_row(
                &[(0, 3), (1, 5)],
                None,
                Some(10),
                &boxes,
                &opens,
                &int_kinds
            ),
            super::ScaleResult::Unchanged
        );
        // Invalid slot after a coprime prefix or with zero coeff still reports Invalid.
        assert_eq!(
            super::RowMath::scale_row(
                &[(0, 1), (9, 2)],
                None,
                Some(10),
                &boxes,
                &opens,
                &int_kinds
            ),
            super::ScaleResult::Invalid
        );
        assert_eq!(
            super::RowMath::scale_row(
                &[(0, 1), (9, 0)],
                None,
                Some(10),
                &boxes,
                &opens,
                &int_kinds
            ),
            super::ScaleResult::Invalid
        );
        // Integer row with fixed term 2 * 3 = 6 folded out, then divided by gcd = 4 with ceil/floor.
        assert_eq!(
            super::RowMath::scale_row(
                &[(0, 4), (1, -8), (2, 2)],
                Some(7),
                Some(17),
                &boxes,
                &opens,
                &int_kinds,
            ),
            super::ScaleResult::Scaled {
                terms: vec![(0, 1), (1, -2)],
                lower: Some(1),
                upper: Some(2),
                gcd: 4,
            }
        );
        // Mixed row declines scaling when gcd does not divide folded side evenly.
        assert_eq!(
            super::RowMath::scale_row(
                &[(0, 4), (1, -8), (2, 2)],
                Some(7),
                Some(18),
                &boxes,
                &opens,
                &mixed_kinds,
            ),
            super::ScaleResult::Unchanged
        );
        // Fixed and continuous terms after gcd already reaches 1 remain Unchanged.
        assert_eq!(
            super::RowMath::scale_row(
                &[(0, 1), (1, 2), (2, 3)],
                Some(0),
                Some(10),
                &boxes,
                &opens,
                &mixed_kinds,
            ),
            super::ScaleResult::Unchanged
        );
        // All-fixed rows classify tautological vs infeasible.
        assert_eq!(
            super::RowMath::scale_row(&[(2, 2)], Some(6), Some(6), &boxes, &opens, &int_kinds),
            super::ScaleResult::Tautological
        );
        assert_eq!(
            super::RowMath::scale_row(&[(2, 2)], Some(7), Some(9), &boxes, &opens, &int_kinds),
            super::ScaleResult::Infeasible
        );
        // fixed_sum overflow: gcd == 1 returns Unchanged; all-fixed and gcd > 1 return Invalid.
        let mut overflow_all_fixed = vec![(3, i64::MAX - 1); 2049];
        assert_eq!(
            super::RowMath::scale_row(
                &overflow_all_fixed,
                None,
                Some(0),
                &boxes,
                &opens,
                &int_kinds
            ),
            super::ScaleResult::Invalid
        );
        overflow_all_fixed.push((0, 2));
        assert_eq!(
            super::RowMath::scale_row(
                &overflow_all_fixed,
                None,
                Some(0),
                &boxes,
                &opens,
                &int_kinds
            ),
            super::ScaleResult::Invalid
        );
        overflow_all_fixed.push((1, 1));
        assert_eq!(
            super::RowMath::scale_row(
                &overflow_all_fixed,
                None,
                Some(0),
                &boxes,
                &opens,
                &int_kinds
            ),
            super::ScaleResult::Unchanged
        );
    }

    #[test]
    fn floor_and_ceil_div_handle_i128_min_extremes() {
        assert_eq!(
            super::RowMath::floor_div(i128::MIN, -2),
            Some(1_i128 << 126)
        );
        assert_eq!(
            super::RowMath::ceil_div(i128::MIN, 2),
            Some(-(1_i128 << 126))
        );
        assert_eq!(super::RowMath::floor_div(i128::MIN, i128::MIN), Some(1));
        assert_eq!(super::RowMath::ceil_div(i128::MIN, i128::MIN), Some(1));
        assert_eq!(super::RowMath::floor_div(1, i128::MIN), Some(-1));
        assert_eq!(super::RowMath::ceil_div(1, i128::MIN), Some(0));
        assert_eq!(super::RowMath::floor_div(-1, i128::MIN), Some(0));
        assert_eq!(super::RowMath::ceil_div(-1, i128::MIN), Some(1));
        assert_eq!(super::RowMath::floor_div(i128::MAX, i128::MIN), Some(-1));
        assert_eq!(super::RowMath::ceil_div(i128::MAX, i128::MIN), Some(0));
        assert_eq!(super::RowMath::floor_div(i128::MIN, -1), None);
        assert_eq!(super::RowMath::ceil_div(i128::MIN, -1), None);
    }

    #[test]
    fn general_integer_tightening_keeps_the_integer_set() {
        let boxes = [
            domain::Bounds::new(0, 3).unwrap(),
            domain::Bounds::new(0, 2).unwrap(),
        ];
        let opens = [math::Open::default(), math::Open::default()];
        let terms = [(0_u32, 5_i64), (1_u32, 3_i64)];
        let span = math::Span::over(&terms, &boxes, &opens).unwrap();
        assert_eq!(span.most, 21);

        // 5x + 3y <= 18 -> 3x + 3y <= 12 (m = 16, d = 2).
        let step =
            super::RowMath::try_step_int_tighten((None, Some(18)), span, boxes[0], opens[0], 5)
                .expect("should tighten");
        assert_eq!(step.new_coeff, 3);
        assert_eq!(step.next_lower, None);
        assert_eq!(step.next_upper, Some(12));

        let mut old_set = Vec::new();
        let mut new_set = Vec::new();
        for x in 0..=3_i64 {
            for y in 0..=2_i64 {
                if 5 * x + 3 * y <= 18 {
                    old_set.push((x, y));
                }
                if 3 * x + 3 * y <= 12 {
                    new_set.push((x, y));
                }
            }
        }
        assert_eq!(old_set, new_set);
    }

    #[test]
    fn general_integer_tightening_mirrors_unit_span_and_overflow() {
        let boxes = [
            domain::Bounds::new(-2, 1).unwrap(),
            domain::Bounds::new(0, 2).unwrap(),
        ];
        let opens = [math::Open::default(), math::Open::default()];

        // Negative coeff on <= row: -5x + 3y <= 14, x in [-2, 1], y in [0, 2] (most = 16, m = 11, d = 3).
        let neg_le = [(0_u32, -5_i64), (1_u32, 3_i64)];
        let span_nl = math::Span::over(&neg_le, &boxes, &opens).unwrap();
        let s_nl =
            super::RowMath::try_step_int_tighten((None, Some(14)), span_nl, boxes[0], opens[0], -5)
                .expect("neg <=");
        assert_eq!(s_nl.new_coeff, -2);
        assert_eq!(s_nl.next_upper, Some(14 + 3 * (-2)));
        for x in -2..=1_i64 {
            for y in 0..=2_i64 {
                assert_eq!(
                    -5 * x + 3 * y <= 14,
                    i128::from(s_nl.new_coeff) * i128::from(x) + 3 * i128::from(y)
                        <= s_nl.next_upper.unwrap()
                );
            }
        }

        // Positive coeff on >= row: 5x + 3y >= -8, x in [-2, 1], y in [0, 2].
        // least = -10, m = -5 > -8, d = 3 -> 2x + 3y >= -8 - 3*(-2) = -2.
        let pos_ge = [(0_u32, 5_i64), (1_u32, 3_i64)];
        let span_pg = math::Span::over(&pos_ge, &boxes, &opens).unwrap();
        let s_pg =
            super::RowMath::try_step_int_tighten((Some(-8), None), span_pg, boxes[0], opens[0], 5)
                .expect("pos >=");
        assert_eq!(s_pg.new_coeff, 2);
        assert_eq!(s_pg.next_lower, Some(-2));
        for x in -2..=1_i64 {
            for y in 0..=2_i64 {
                assert_eq!(
                    5 * x + 3 * y >= -8,
                    i128::from(s_pg.new_coeff) * i128::from(x) + 3 * i128::from(y)
                        >= s_pg.next_lower.unwrap()
                );
            }
        }

        // Negative coeff on >= row: -5x + 3y >= -3, x in [-2, 1], y in [0, 2].
        // least = -5, m = 0 > -3, d = 3 -> -2x + 3y >= -3 + 3*1 = 0.
        let neg_ge = [(0_u32, -5_i64), (1_u32, 3_i64)];
        let span_ng = math::Span::over(&neg_ge, &boxes, &opens).unwrap();
        let s_ng =
            super::RowMath::try_step_int_tighten((Some(-3), None), span_ng, boxes[0], opens[0], -5)
                .expect("neg >=");
        assert_eq!(s_ng.new_coeff, -2);
        assert_eq!(s_ng.next_lower, Some(0));
        for x in -2..=1_i64 {
            for y in 0..=2_i64 {
                assert_eq!(
                    -5 * x + 3 * y >= -3,
                    i128::from(s_ng.new_coeff) * i128::from(x) + 3 * i128::from(y)
                        >= s_ng.next_lower.unwrap()
                );
            }
        }

        // Unit-span parity.
        let ub = domain::Bounds::new(2, 3).unwrap();
        let uspan = math::Span {
            least: 0,
            most: 15,
            open_least: 0,
            open_most: 0,
        };
        assert_eq!(
            super::RowMath::try_step_int_tighten(
                (None, Some(13)),
                uspan,
                ub,
                math::Open::default(),
                5
            ),
            super::RowMath::try_step_unit_span_tighten((None, Some(13)), uspan, 2, 5),
        );
        assert_eq!(
            super::RowMath::try_step_int_tighten(
                (Some(2), None),
                uspan,
                ub,
                math::Open::default(),
                -5
            ),
            super::RowMath::try_step_unit_span_tighten((Some(2), None), uspan, 2, -5),
        );

        // Overflow near domain::Bounds::LIMIT / i64::MAX / i128::MAX declines cleanly instead of wrapping.
        let big_b = domain::Bounds::new(0, domain::Bounds::LIMIT).unwrap();
        let big_span = math::Span {
            least: 0,
            most: i128::MAX,
            open_least: 0,
            open_most: 0,
        };
        assert!(
            super::RowMath::try_step_int_tighten(
                (None, Some(i128::MAX)),
                big_span,
                big_b,
                math::Open::default(),
                i64::MAX,
            )
            .is_none()
        );
        let shift_overflow_span = math::Span {
            least: 0,
            most: i128::MAX - 2,
            open_least: 0,
            open_most: 0,
        };
        assert!(
            super::RowMath::try_step_int_tighten(
                (None, Some(i128::MAX)),
                shift_overflow_span,
                big_b,
                math::Open::default(),
                i64::MAX,
            )
            .is_none()
        );
        assert!(
            super::apply_tighten_with_slack(
                (None, Some(i128::MAX)),
                i128::MAX - 5,
                i128::from(i64::MAX),
                i64::MAX,
            )
            .is_none()
        );
        assert!(
            super::apply_tighten_with_slack(
                (Some(i128::MIN), None),
                i128::MIN + 5,
                i128::from(i64::MIN),
                i64::MIN,
            )
            .is_none()
        );
    }
}
