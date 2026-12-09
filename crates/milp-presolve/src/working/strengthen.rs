//! Exact `i128` row arithmetic for activity folding, GCD scaling, and coefficient tightening.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.

use milp_core::domain;
use milp_core::model::column;

use crate::settings;
use crate::working::row;

/// Result of folding fixed columns and dividing a row by its term GCD.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ScaleResult {
    Unchanged,
    Scaled {
        terms: Vec<(u32, i64)>,
        lower: Option<i128>,
        upper: Option<i128>,
    },
    Tautological,
    Infeasible,
    Invalid,
}

/// Output of one validated coefficient tightening step on a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tightened {
    pub(crate) pos: usize,
    pub(crate) coeff: i64,
    pub(crate) lower: Option<i128>,
    pub(crate) upper: Option<i128>,
}

/// Intermediate state returned by [`RowMath::step_unit_span_tighten`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TightenStep {
    pub(crate) new_a: i64,
    pub(crate) next_lower: Option<i128>,
    pub(crate) next_upper: Option<i128>,
    pub(crate) next_most: i128,
    pub(crate) next_least: i128,
}

/// Folded row sides `(lower, upper)` after removing fixed column contributions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FoldedSides {
    pub(crate) lower: Option<i128>,
    pub(crate) upper: Option<i128>,
}

/// Exact integer and rational-free row arithmetic helpers.
pub(crate) struct RowMath;

impl RowMath {
    pub(crate) fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
        if a == 1 || b == 1 {
            return 1;
        }
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }

        a
    }

    pub(crate) fn prescreen_divides_i128(val: i128, divisor_abs: i128, max_abs: i128) -> bool {
        if divisor_abs <= 1 {
            return true;
        }
        if val.abs() <= max_abs && divisor_abs <= max_abs {
            let inv = 1.0_f64 / (divisor_abs as f64);
            let q = (val as f64) * inv;
            if (q - q.round()).abs() > 1e-3 {
                return false;
            }
        }

        val % divisor_abs == 0
    }

    pub(crate) fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
        if a == 1 || b == 1 {
            return 1;
        }
        while b != 0 {
            if let (Ok(a64), Ok(b64)) = (u64::try_from(a), u64::try_from(b)) {
                return u128::from(Self::gcd_u64(a64, b64));
            }
            let r = a % b;
            a = b;
            b = r;
        }

        a
    }

    pub(crate) fn lcm_u128(a: u128, b: u128) -> Option<u128> {
        if a == 0 || b == 0 {
            return Some(0);
        }
        let g = Self::gcd_u128(a, b);

        (a / g).checked_mul(b)
    }

    pub(crate) fn floor_div(numerator: i128, denominator: i128) -> Option<i128> {
        if denominator == 0 {
            return None;
        }
        if denominator > 0 {
            numerator.checked_div_euclid(denominator)
        } else {
            numerator
                .checked_neg()?
                .checked_div_euclid(denominator.checked_neg()?)
        }
    }

    pub(crate) fn ceil_div(numerator: i128, denominator: i128) -> Option<i128> {
        if denominator == 0 {
            return None;
        }
        if denominator > 0 {
            numerator
                .checked_neg()?
                .checked_div_euclid(denominator)?
                .checked_neg()
        } else {
            numerator
                .checked_div_euclid(denominator.checked_neg()?)?
                .checked_neg()
        }
    }

    pub(crate) fn is_unit_span_integer(
        idx: usize,
        boxes: &[domain::Bounds],
        opens: &[row::Open],
        kinds: &[column::Integrality],
    ) -> bool {
        let Some(&bounds) = boxes.get(idx) else {
            return false;
        };
        let Some(&open) = opens.get(idx) else {
            return false;
        };
        let Some(&kind) = kinds.get(idx) else {
            return false;
        };

        kind == column::Integrality::Integer
            && open.both_bounded()
            && bounds.lower().checked_add(1) == Some(bounds.upper())
    }

    pub(crate) fn fixed_sum(
        terms: &[(u32, i64)],
        boxes: &[domain::Bounds],
        opens: &[row::Open],
    ) -> Option<i128> {
        let mut sum = 0_i128;
        for &(slot, a) in terms {
            let idx = usize::try_from(slot).ok()?;
            let bounds = *boxes.get(idx)?;
            let open = *opens.get(idx)?;
            if open.both_bounded() && bounds.is_fixed() {
                sum = sum.checked_add(i128::from(a).checked_mul(i128::from(bounds.lower()))?)?;
            }
        }

        Some(sum)
    }

    pub(crate) fn fold_sides(
        terms: &[(u32, i64)],
        lower: Option<i128>,
        upper: Option<i128>,
        boxes: &[domain::Bounds],
        opens: &[row::Open],
    ) -> Option<FoldedSides> {
        let fixed = Self::fixed_sum(terms, boxes, opens)?;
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

    /// Divides an integer-only row by `gcd(|a_j|)` (tightening fractional sides via ceil/floor),
    /// or divides any row with continuous terms when `d > 1` divides every finite side evenly.
    pub(crate) fn scale_row(
        terms: &[(u32, i64)],
        lower: Option<i128>,
        upper: Option<i128>,
        columns: row::ColumnView<'_>,
    ) -> ScaleResult {
        Self::scale_row_prescreened(
            terms,
            lower,
            upper,
            columns,
            settings::PrescreenBits::DEFAULT.max_abs(),
        )
    }

    pub(crate) fn scale_row_prescreened(
        terms: &[(u32, i64)],
        lower: Option<i128>,
        upper: Option<i128>,
        columns: row::ColumnView<'_>,
        prescreen_max_abs: i128,
    ) -> ScaleResult {
        if terms.is_empty() {
            return ScaleResult::Unchanged;
        }
        let mut g = 0_u64;
        let mut unfixed_count = 0_usize;
        for &(slot, coeff) in terms {
            if coeff == 0 {
                continue;
            }
            let Ok(idx) = usize::try_from(slot) else {
                return ScaleResult::Invalid;
            };
            let (Some(&bounds), Some(&open)) = (columns.boxes.get(idx), columns.opens.get(idx))
            else {
                return ScaleResult::Invalid;
            };
            if open.both_bounded() && bounds.is_fixed() {
                continue;
            }
            unfixed_count = unfixed_count.saturating_add(1);
            let abs_c = coeff.unsigned_abs();
            if abs_c == 1 {
                return ScaleResult::Unchanged;
            }
            g = Self::gcd_u64(g, abs_c);
            if g == 1 {
                return ScaleResult::Unchanged;
            }
        }
        if unfixed_count == 0 {
            let Some(folded) = Self::fold_sides(terms, lower, upper, columns.boxes, columns.opens)
            else {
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
        let mut all_integral = true;
        let mut any_fixed = false;
        let mut unfixed_terms: Vec<(u32, i64)> = Vec::with_capacity(unfixed_count);
        for &(slot, coeff) in terms {
            if coeff == 0 {
                continue;
            }
            let Ok(idx) = usize::try_from(slot) else {
                return ScaleResult::Invalid;
            };
            let (Some(&bounds), Some(&open), Some(&kind)) = (
                columns.boxes.get(idx),
                columns.opens.get(idx),
                columns.kinds.get(idx),
            ) else {
                return ScaleResult::Invalid;
            };
            if open.both_bounded() && bounds.is_fixed() {
                any_fixed = true;
                continue;
            }
            if kind != column::Integrality::Integer {
                all_integral = false;
            }
            unfixed_terms.push((slot, coeff));
        }
        let Some(folded) = Self::fold_sides(terms, lower, upper, columns.boxes, columns.opens)
        else {
            return ScaleResult::Invalid;
        };
        if !all_integral
            && (folded
                .lower
                .is_some_and(|lo| !Self::prescreen_divides_i128(lo, d_i128, prescreen_max_abs))
                || folded
                    .upper
                    .is_some_and(|hi| !Self::prescreen_divides_i128(hi, d_i128, prescreen_max_abs)))
        {
            return ScaleResult::Unchanged;
        }
        let new_lower = match folded.lower {
            Some(value) => match Self::ceil_div(value, d_i128) {
                Some(divided) => Some(divided),
                None => return ScaleResult::Invalid,
            },
            None => None,
        };
        let new_upper = match folded.upper {
            Some(value) => match Self::floor_div(value, d_i128) {
                Some(divided) => Some(divided),
                None => return ScaleResult::Invalid,
            },
            None => None,
        };
        if let (Some(lo), Some(hi)) = (new_lower, new_upper)
            && lo > hi
        {
            return ScaleResult::Infeasible;
        }
        if new_lower.is_some_and(|v| !side_fits(v)) || new_upper.is_some_and(|v| !side_fits(v)) {
            return ScaleResult::Invalid;
        }
        let mut scaled = Vec::with_capacity(if any_fixed {
            terms.len()
        } else {
            unfixed_terms.len()
        });
        for (slot, coeff) in unfixed_terms {
            let Ok(new_coeff) = i64::try_from(i128::from(coeff) / d_i128) else {
                return ScaleResult::Invalid;
            };
            scaled.push((slot, new_coeff));
        }
        let _ = any_fixed;

        ScaleResult::Scaled {
            terms: scaled,
            lower: new_lower,
            upper: new_upper,
        }
    }

    pub(crate) fn unit_span_slack_value(
        terms: &[(u32, i64)],
        lower: Option<i128>,
        upper: Option<i128>,
        columns: row::ColumnView<'_>,
        column: u32,
    ) -> Option<i64> {
        let idx = usize::try_from(column).ok()?;
        if !Self::is_unit_span_integer(idx, columns.boxes, columns.opens, columns.kinds) {
            return None;
        }
        let bounds = *columns.boxes.get(idx)?;
        let mut found_a: Option<i64> = None;
        for &(slot, a) in terms {
            if slot == column {
                if found_a.is_some() {
                    return None;
                }
                found_a = Some(a);
            }
        }
        let a = found_a?;
        if a == 0 {
            return None;
        }
        match (lower, upper) {
            (None, Some(_)) => match a > 0 {
                true => Some(bounds.lower()),
                false => Some(bounds.upper()),
            },
            (Some(_), None) => match a < 0 {
                true => Some(bounds.lower()),
                false => Some(bounds.upper()),
            },
            _ => None,
        }
    }

    pub(crate) fn global_slack_bound_at_most(most: i128, a: i64) -> Option<i128> {
        match a > 0 {
            true => most.checked_sub(i128::from(a)),
            false => most.checked_add(i128::from(a)),
        }
    }

    pub(crate) fn global_slack_bound_at_least(least: i128, a: i64) -> Option<i128> {
        match a < 0 {
            true => least.checked_sub(i128::from(a)),
            false => least.checked_add(i128::from(a)),
        }
    }

    pub(crate) fn max_delta_from_slack_at_most(m_slack: i128, upper: i128, a: i64) -> Option<i64> {
        let abs_a = i128::from(a).abs();
        if abs_a <= 1 || m_slack >= upper {
            return None;
        }
        let raw = upper.checked_sub(m_slack)?;
        let clamped = raw.min(abs_a.checked_sub(1)?);
        if clamped <= 0 {
            return None;
        }

        i64::try_from(clamped).ok()
    }

    pub(crate) fn max_delta_from_slack_at_least(m_slack: i128, lower: i128, a: i64) -> Option<i64> {
        let abs_a = i128::from(a).abs();
        if abs_a <= 1 || m_slack <= lower {
            return None;
        }
        let raw = m_slack.checked_sub(lower)?;
        let clamped = raw.min(abs_a.checked_sub(1)?);
        if clamped <= 0 {
            return None;
        }

        i64::try_from(clamped).ok()
    }

    pub(crate) fn step_unit_span_tighten(
        (cur_lower, cur_upper): (Option<i128>, Option<i128>),
        (most, least): (i128, i128),
        fixed_sum: i128,
        col_lower: i64,
        a: i64,
        delta: i64,
        m_slack: i128,
    ) -> Option<TightenStep> {
        if delta <= 0 || a == 0 {
            return None;
        }
        let d = i128::from(delta);
        let l = i128::from(col_lower);
        let lp1 = l.checked_add(1)?;
        match (cur_lower, cur_upper) {
            (None, Some(u)) => {
                let allowed = Self::max_delta_from_slack_at_most(m_slack, u, a)?;
                if delta > allowed {
                    return None;
                }
                let (new_a, new_u, next_most) = match a > 0 {
                    true => {
                        let shift = d.checked_mul(lp1)?;
                        (
                            i64::try_from(i128::from(a).checked_sub(d)?).ok()?,
                            u.checked_sub(shift)?,
                            most.checked_sub(shift)?,
                        )
                    }
                    false => {
                        let shift = d.checked_mul(l)?;
                        (
                            i64::try_from(i128::from(a).checked_add(d)?).ok()?,
                            u.checked_add(shift)?,
                            most.checked_add(shift)?,
                        )
                    }
                };
                if new_a == 0 || !side_fits(new_u.checked_sub(fixed_sum)?) {
                    return None;
                }

                Some(TightenStep {
                    new_a,
                    next_lower: None,
                    next_upper: Some(new_u),
                    next_most,
                    next_least: least,
                })
            }
            (Some(lo), None) => {
                let allowed = Self::max_delta_from_slack_at_least(m_slack, lo, a)?;
                if delta > allowed {
                    return None;
                }
                let (new_a, new_l, next_least) = match a < 0 {
                    true => {
                        let shift = d.checked_mul(lp1)?;
                        (
                            i64::try_from(i128::from(a).checked_add(d)?).ok()?,
                            lo.checked_add(shift)?,
                            least.checked_add(shift)?,
                        )
                    }
                    false => {
                        let shift = d.checked_mul(l)?;
                        (
                            i64::try_from(i128::from(a).checked_sub(d)?).ok()?,
                            lo.checked_sub(shift)?,
                            least.checked_sub(shift)?,
                        )
                    }
                };
                if new_a == 0 || !side_fits(new_l.checked_sub(fixed_sum)?) {
                    return None;
                }

                Some(TightenStep {
                    new_a,
                    next_lower: Some(new_l),
                    next_upper: None,
                    next_most: most,
                    next_least,
                })
            }
            _ => None,
        }
    }

    pub(crate) fn apply_coefficient_tighten(
        terms: &[(u32, i64)],
        lower: Option<i128>,
        upper: Option<i128>,
        columns: row::ColumnView<'_>,
        column: u32,
        delta: i64,
    ) -> Option<Tightened> {
        let span = row::Span::over(terms, columns.boxes, columns.opens)?;
        let m_slack = match (lower, upper) {
            (None, Some(_)) if span.open().1 == 0 => {
                let a = terms
                    .iter()
                    .find(|&&(slot, _)| slot == column)
                    .map(|&(_, a)| a)?;
                Self::global_slack_bound_at_most(span.most(), a)?
            }
            (Some(_), None) if span.open().0 == 0 => {
                let a = terms
                    .iter()
                    .find(|&&(slot, _)| slot == column)
                    .map(|&(_, a)| a)?;
                Self::global_slack_bound_at_least(span.least(), a)?
            }
            _ => return None,
        };

        Self::apply_coefficient_tighten_with_bound(
            terms, lower, upper, columns, column, delta, m_slack,
        )
    }

    pub(crate) fn apply_coefficient_tighten_with_bound(
        terms: &[(u32, i64)],
        lower: Option<i128>,
        upper: Option<i128>,
        columns: row::ColumnView<'_>,
        column: u32,
        delta: i64,
        m_slack: i128,
    ) -> Option<Tightened> {
        let (boxes, opens, kinds) = (columns.boxes, columns.opens, columns.kinds);
        if delta <= 0 {
            return None;
        }
        let col_idx = usize::try_from(column).ok()?;
        if !Self::is_unit_span_integer(col_idx, boxes, opens, kinds) {
            return None;
        }
        let col_lower = boxes.get(col_idx)?.lower();
        let mut found_pos = None;
        for (pos, &(slot, _)) in terms.iter().enumerate() {
            if slot == column {
                if found_pos.is_some() {
                    return None;
                }
                found_pos = Some(pos);
            }
        }
        let pos = found_pos?;
        let (_, a) = *terms.get(pos)?;
        let span = row::Span::over(terms, boxes, opens)?;
        match (lower, upper) {
            (None, Some(_)) if span.open().1 == 0 => {}
            (Some(_), None) if span.open().0 == 0 => {}
            _ => return None,
        }
        let fixed_sum = Self::fixed_sum(terms, boxes, opens)?;
        let step = Self::step_unit_span_tighten(
            (lower, upper),
            (span.most(), span.least()),
            fixed_sum,
            col_lower,
            a,
            delta,
            m_slack,
        )?;

        Some(Tightened {
            pos,
            coeff: step.new_a,
            lower: step.next_lower,
            upper: step.next_upper,
        })
    }
}

pub(crate) fn side_fits(value: i128) -> bool {
    i64::try_from(value)
        .is_ok_and(|side| side.unsigned_abs() <= domain::Bounds::LIMIT.unsigned_abs())
}
