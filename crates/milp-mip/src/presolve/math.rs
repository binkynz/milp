//! Exact `i128` row arithmetic, activity spans, implied bounds, GCD scaling, and coefficient tightening.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed
//!   integer programming problems. ORSA Journal on Computing 6(4):445-454.

use std::collections::BTreeMap;

use milp_core::{domain, problem};

use crate::policy;

/// Side boundedness tracking open lower/upper infinity counts on columns and spans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Open {
    /// Column lower bound is free (infinite `-oo`).
    pub lower_open: bool,
    /// Column upper bound is free (infinite `+oo`).
    pub upper_open: bool,
}

impl Open {
    /// Returns both lower and upper endpoints bounded finitely.
    #[must_use]
    pub const fn both_bounded(self) -> bool {
        !self.lower_open && !self.upper_open
    }

    /// Returns whether lower endpoint is open (`-oo`).
    #[must_use]
    pub const fn is_lower_open(self) -> bool {
        self.lower_open
    }

    /// Returns whether upper endpoint is open (`+oo`).
    #[must_use]
    pub const fn is_upper_open(self) -> bool {
        self.upper_open
    }
}

/// Exact row activity interval `[least, most]` together with open-infinity counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// Minimum reachable activity computed from finite bounded contributions.
    pub least: i128,
    /// Maximum reachable activity computed from finite bounded contributions.
    pub most: i128,
    /// Count of terms contributing `-oo` to `least`.
    pub open_least: usize,
    /// Count of terms contributing `+oo` to `most`.
    pub open_most: usize,
}

impl Span {
    /// Zero empty span.
    pub const ZERO: Self = Self {
        least: 0,
        most: 0,
        open_least: 0,
        open_most: 0,
    };

    /// Computes exact `(least, most)` and open-infinity counts over `terms`.
    #[must_use]
    pub fn over(terms: &[(u32, i64)], boxes: &[domain::Bounds], opens: &[Open]) -> Option<Self> {
        let mut least = 0_i128;
        let mut most = 0_i128;
        let mut open_least = 0_usize;
        let mut open_most = 0_usize;

        for &(slot, a) in terms {
            if a == 0 {
                continue;
            }
            let idx = usize::try_from(slot).ok()?;
            let bounds = *boxes.get(idx)?;
            let open = *opens.get(idx)?;
            let coeff = i128::from(a);

            if a > 0 {
                if open.lower_open {
                    open_least = open_least.saturating_add(1);
                } else {
                    least = least.checked_add(coeff.checked_mul(i128::from(bounds.lower()))?)?;
                }
                if open.upper_open {
                    open_most = open_most.saturating_add(1);
                } else {
                    most = most.checked_add(coeff.checked_mul(i128::from(bounds.upper()))?)?;
                }
            } else {
                if open.upper_open {
                    open_least = open_least.saturating_add(1);
                } else {
                    least = least.checked_add(coeff.checked_mul(i128::from(bounds.upper()))?)?;
                }
                if open.lower_open {
                    open_most = open_most.saturating_add(1);
                } else {
                    most = most.checked_add(coeff.checked_mul(i128::from(bounds.lower()))?)?;
                }
            }
        }

        Some(Self {
            least,
            most,
            open_least,
            open_most,
        })
    }

    /// Updates `self` in `O(1)` when a single closed-box term's coefficient changes
    /// from `old_a` to `new_a`. Returns `false` if the column is open-ended or `i128` overflows.
    #[must_use]
    pub fn adjust_term_coeff(
        &mut self,
        old_a: i64,
        new_a: i64,
        bounds: domain::Bounds,
        open: Open,
    ) -> bool {
        if !open.both_bounded() {
            return false;
        }
        let lo = i128::from(bounds.lower());
        let hi = i128::from(bounds.upper());
        let old_c = i128::from(old_a);
        let new_c = i128::from(new_a);

        let (old_min, old_max) = if old_a >= 0 {
            let (Some(mn), Some(mx)) = (old_c.checked_mul(lo), old_c.checked_mul(hi)) else {
                return false;
            };
            (mn, mx)
        } else {
            let (Some(mn), Some(mx)) = (old_c.checked_mul(hi), old_c.checked_mul(lo)) else {
                return false;
            };
            (mn, mx)
        };
        let (new_min, new_max) = if new_a >= 0 {
            let (Some(mn), Some(mx)) = (new_c.checked_mul(lo), new_c.checked_mul(hi)) else {
                return false;
            };
            (mn, mx)
        } else {
            let (Some(mn), Some(mx)) = (new_c.checked_mul(hi), new_c.checked_mul(lo)) else {
                return false;
            };
            (mn, mx)
        };

        let (Some(next_least), Some(next_most)) = (
            self.least
                .checked_sub(old_min)
                .and_then(|v| v.checked_add(new_min)),
            self.most
                .checked_sub(old_max)
                .and_then(|v| v.checked_add(new_max)),
        ) else {
            return false;
        };
        self.least = next_least;
        self.most = next_most;
        true
    }

    /// Removes one term's exact contribution (`coeff`, `bounds`, `open`) from `self` in `O(1)`.
    ///
    /// Returns `None` if removing the term would underflow open counts or overflow `i128`.
    #[must_use]
    pub fn without_term(&self, coeff: i64, bounds: domain::Bounds, open: Open) -> Option<Self> {
        if coeff == 0 {
            return Some(*self);
        }
        let c = i128::from(coeff);
        let (min_open, min_val, max_open, max_val) = if coeff > 0 {
            (
                open.lower_open,
                (!open.lower_open).then(|| c.checked_mul(i128::from(bounds.lower()))),
                open.upper_open,
                (!open.upper_open).then(|| c.checked_mul(i128::from(bounds.upper()))),
            )
        } else {
            (
                open.upper_open,
                (!open.upper_open).then(|| c.checked_mul(i128::from(bounds.upper()))),
                open.lower_open,
                (!open.lower_open).then(|| c.checked_mul(i128::from(bounds.lower()))),
            )
        };
        let open_least = if min_open {
            self.open_least.checked_sub(1)?
        } else {
            self.open_least
        };
        let open_most = if max_open {
            self.open_most.checked_sub(1)?
        } else {
            self.open_most
        };
        let least = if let Some(v_opt) = min_val {
            self.least.checked_sub(v_opt?)?
        } else {
            self.least
        };
        let most = if let Some(v_opt) = max_val {
            self.most.checked_sub(v_opt?)?
        } else {
            self.most
        };

        Some(Self {
            least,
            most,
            open_least,
            open_most,
        })
    }

    /// Returns `(open_least, open_most)` pair.
    #[must_use]
    pub const fn open(self) -> (usize, usize) {
        (self.open_least, self.open_most)
    }

    /// Returns true if current domain bounds violate `[lower, upper]`.
    #[must_use]
    pub fn is_infeasible(self, lower: Option<i128>, upper: Option<i128>) -> bool {
        if let Some(lo) = lower
            && self.open_most == 0
            && self.most < lo
        {
            return true;
        }
        if let Some(hi) = upper
            && self.open_least == 0
            && self.least > hi
        {
            return true;
        }

        false
    }

    /// Returns true if EVERY assignment in the active column box satisfies `[lower, upper]`.
    #[must_use]
    pub fn always_satisfied(self, lower: Option<i128>, upper: Option<i128>) -> bool {
        let lower_ok = match lower {
            Some(lo) => self.open_least == 0 && self.least >= lo,
            None => true,
        };
        let upper_ok = match upper {
            Some(hi) => self.open_most == 0 && self.most <= hi,
            None => true,
        };

        lower_ok && upper_ok
    }
}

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

/// Intermediate state emitted by unit-span integer coefficient tightening.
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
pub struct FoldedSides {
    /// Residual lower limit.
    pub lower: Option<i128>,
    /// Residual upper limit.
    pub upper: Option<i128>,
}

/// Namespace of exact rational-free `i128` row arithmetic operations.
pub struct RowMath;

/// Borrowed view of column domain slices needed by exact row propagation.
#[derive(Clone, Copy, Debug)]
pub struct ColumnDomains<'a> {
    /// Column bounds.
    pub boxes: &'a [domain::Bounds],
    /// Open-infinity descriptors per column.
    pub opens: &'a [Open],
    /// Column integrality specifications.
    pub kinds: &'a [problem::column::Integrality],
}

impl RowMath {
    /// Exact Euclidean GCD for unsigned 64-bit magnitudes.
    #[must_use]
    pub const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }

        a
    }

    /// Exact Euclidean GCD for unsigned 128-bit magnitudes.
    #[must_use]
    pub fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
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

    /// Exact overflow-checked LCM for unsigned 128-bit magnitudes.
    #[must_use]
    pub fn lcm_u128(a: u128, b: u128) -> Option<u128> {
        if a == 0 || b == 0 {
            return Some(0);
        }
        let g = Self::gcd_u128(a, b);

        (a / g).checked_mul(b)
    }

    /// Exact integer floor `floor(numerator / denominator)` for `denominator != 0`.
    #[must_use]
    pub fn floor_div(numerator: i128, denominator: i128) -> Option<i128> {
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

    /// Exact integer ceiling `ceil(numerator / denominator)` for `denominator != 0`.
    #[must_use]
    pub fn ceil_div(numerator: i128, denominator: i128) -> Option<i128> {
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

    /// Returns true if column `idx` is an integer with `[l, l + 1]` unit domain.
    #[must_use]
    pub fn is_unit_span_integer(
        idx: usize,
        boxes: &[domain::Bounds],
        opens: &[Open],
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

    /// Sums constant contribution `a_j * v_j` over all fixed columns in `terms`.
    #[must_use]
    pub fn fixed_sum(
        terms: &[(u32, i64)],
        boxes: &[domain::Bounds],
        opens: &[Open],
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

    /// Computes residual sides `(lower - fixed, upper - fixed)`.
    #[must_use]
    pub fn fold_sides(
        terms: &[(u32, i64)],
        lower: Option<i128>,
        upper: Option<i128>,
        boxes: &[domain::Bounds],
        opens: &[Open],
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

    /// Divides an all-integer row by `gcd(|a_j|)` (tightening integer sides via
    /// ceil/floor), or divides mixed rows when `gcd` divides every finite side evenly.
    #[must_use]
    pub fn scale_row(
        terms: &[(u32, i64)],
        lower: Option<i128>,
        upper: Option<i128>,
        boxes: &[domain::Bounds],
        opens: &[Open],
        kinds: &[problem::column::Integrality],
    ) -> ScaleResult {
        if terms.is_empty() {
            return ScaleResult::Unchanged;
        }
        let mut g = 0_u64;
        let mut unfixed_count = 0_usize;
        let mut all_integral = true;
        let mut unfixed_terms = Vec::with_capacity(terms.len());

        for &(slot, coeff) in terms {
            if coeff == 0 {
                continue;
            }
            let Ok(idx) = usize::try_from(slot) else {
                return ScaleResult::Invalid;
            };
            let (Some(&bounds), Some(&open), Some(&kind)) =
                (boxes.get(idx), opens.get(idx), kinds.get(idx))
            else {
                return ScaleResult::Invalid;
            };
            if open.both_bounded() && bounds.is_fixed() {
                continue;
            }
            if !matches!(kind, problem::column::Integrality::Integer) {
                all_integral = false;
            }
            unfixed_count = unfixed_count.saturating_add(1);
            g = Self::gcd_u64(g, coeff.unsigned_abs());
            unfixed_terms.push((slot, coeff));
        }

        if unfixed_count == 0 {
            let Some(folded) = Self::fold_sides(terms, lower, upper, boxes, opens) else {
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
        let Some(folded) = Self::fold_sides(terms, lower, upper, boxes, opens) else {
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
        if new_lower.is_some_and(|v| !side_fits(v)) || new_upper.is_some_and(|v| !side_fits(v)) {
            return ScaleResult::Invalid;
        }

        let mut scaled = Vec::with_capacity(unfixed_terms.len());
        for (slot, coeff) in unfixed_terms {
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
        span: Span,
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

            // Upper side constraint a^T x <= U:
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

            // Lower side constraint a^T x >= L:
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

    /// Computes exact unit-span coefficient reduction `(new_coeff, new_lo, new_hi)`.
    ///
    /// Applies Savelsbergh's coefficient tightening identity on integer variables with `[l, l+1]`
    /// inside a one-sided row whenever the slack of forcing the variable to its active endpoint
    /// is smaller than `|a|`.
    #[must_use]
    pub fn try_step_unit_span_tighten(
        (cur_lower, cur_upper): (Option<i128>, Option<i128>),
        span: Span,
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
        if a == 0 {
            return None;
        }
        let abs_a = i128::from(a).abs();
        if abs_a <= 1 {
            return None;
        }
        let l = i128::from(col_lower);
        let lp1 = l.checked_add(1)?;

        match (cur_lower, cur_upper) {
            (None, Some(u)) => {
                if m_slack >= u {
                    return None;
                }
                let raw = u.checked_sub(m_slack)?;
                let d = raw.min(abs_a.checked_sub(1)?);
                if d <= 0 {
                    return None;
                }
                let (new_a, new_u) = if a > 0 {
                    let shift = d.checked_mul(lp1)?;
                    (
                        i64::try_from(i128::from(a).checked_sub(d)?).ok()?,
                        u.checked_sub(shift)?,
                    )
                } else {
                    let shift = d.checked_mul(l)?;
                    (
                        i64::try_from(i128::from(a).checked_add(d)?).ok()?,
                        u.checked_add(shift)?,
                    )
                };
                if new_a == 0 || !side_fits(new_u) {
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
                let raw = m_slack.checked_sub(lo)?;
                let d = raw.min(abs_a.checked_sub(1)?);
                if d <= 0 {
                    return None;
                }
                let (new_a, new_l) = if a < 0 {
                    let shift = d.checked_mul(lp1)?;
                    (
                        i64::try_from(i128::from(a).checked_add(d)?).ok()?,
                        lo.checked_add(shift)?,
                    )
                } else {
                    let shift = d.checked_mul(l)?;
                    (
                        i64::try_from(i128::from(a).checked_sub(d)?).ok()?,
                        lo.checked_sub(shift)?,
                    )
                };
                if new_a == 0 || !side_fits(new_l) {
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
}

fn clamp_implied_endpoint(
    rem: i128,
    coeff: i128,
    kind: problem::column::Integrality,
    side: domain::Side,
    cur: domain::Bounds,
    open: Open,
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

/// Checks whether `value` fits within solver row side bounds.
#[must_use]
pub fn side_fits(value: i128) -> bool {
    i64::try_from(value)
        .is_ok_and(|side| side.unsigned_abs() <= domain::Bounds::LIMIT.unsigned_abs())
}

/// Result of cancelling one column from a linear row against a live equality row.
pub(crate) struct CrossRowCancel {
    pub terms: Vec<(u32, i64)>,
    pub lower: Option<i128>,
    pub upper: Option<i128>,
}

impl CrossRowCancel {
    /// Returns `true` when cancellation left zero nonzero terms and `0` violates `[lower, upper]`.
    #[must_use]
    pub fn is_empty_infeasible(&self) -> bool {
        self.terms.is_empty()
            && Span {
                least: 0,
                most: 0,
                open_least: 0,
                open_most: 0,
            }
            .is_infeasible(self.lower, self.upper)
    }
}

/// Cancels `pivot` (`a_other != 0`) from `(other_terms, other_lower, other_upper)` using a
/// positive multiple `scale_other > 0` plus `scale_eq` times `(eq_terms, rhs_eq)` when net
/// nonzero count strictly shrinks (`new_terms.len() < other_terms.len()`).
pub(crate) fn cancel_column_with_equality(
    other_terms: &[(u32, i64)],
    other_lower: Option<i128>,
    other_upper: Option<i128>,
    a_other: i64,
    eq_terms: &[(u32, i64)],
    rhs_eq: i128,
    a_eq: i64,
) -> Option<CrossRowCancel> {
    let a_eq_i = i128::from(a_eq);
    let a_other_i = i128::from(a_other);
    let g = RowMath::gcd_u128(a_eq_i.unsigned_abs(), a_other_i.unsigned_abs());
    if g == 0 {
        return None;
    }
    let g_i = i128::try_from(g).ok()?;
    let scale_other = i128::try_from(a_eq_i.unsigned_abs() / g).ok()?;
    if scale_other <= 0 {
        return None;
    }
    let scale_eq = (-(a_other_i / g_i)).checked_mul(a_eq_i.signum())?;

    let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
    for &(s, c) in other_terms {
        let v = i128::from(c).checked_mul(scale_other)?;
        acc.insert(s, v);
    }
    for &(s, c) in eq_terms {
        let v = i128::from(c).checked_mul(scale_eq)?;
        let entry = acc.entry(s).or_insert(0);
        *entry = entry.checked_add(v)?;
    }

    let mut new_terms = Vec::with_capacity(acc.len());
    for (s, val) in acc {
        if val == 0 {
            continue;
        }
        let c64 = i64::try_from(val).ok()?;
        if !domain::Coefficient::admits(i128::from(c64)) {
            return None;
        }
        new_terms.push((s, c64));
    }
    if new_terms.len() >= other_terms.len() {
        return None;
    }

    let shift = rhs_eq.checked_mul(scale_eq)?;
    let new_lo = match other_lower {
        Some(l) => Some(
            l.checked_mul(scale_other)?
                .checked_add(shift)
                .filter(|&v| side_fits(v))?,
        ),
        None => None,
    };
    let new_hi = match other_upper {
        Some(u) => Some(
            u.checked_mul(scale_other)?
                .checked_add(shift)
                .filter(|&v| side_fits(v))?,
        ),
        None => None,
    };

    Some(CrossRowCancel {
        terms: new_terms,
        lower: new_lo,
        upper: new_hi,
    })
}

/// Deterministic integer square root `floor(sqrt(n))`.
#[must_use]
pub(crate) fn integer_sqrt(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut lo = 1_u64;
    let mut hi = n.min(1_u64 << 32);
    while lo < hi {
        let mid = lo.saturating_add(hi.saturating_sub(lo).saturating_add(1) / 2);
        if mid.saturating_mul(mid) <= n {
            lo = mid;
        } else {
            hi = mid.saturating_sub(1);
        }
    }

    lo
}

/// Sublinear nonzeros work-scaling anchor shared between presolve rounds and probing budgets.
#[must_use]
pub(crate) fn effective_presolve_nnz(live_nnz: usize) -> u64 {
    const SATURATION_NNZ: u64 = 24_576;
    const SUBLINEAR_SLOPE: u64 = 64;

    let nnz = u64::try_from(live_nnz.max(1)).unwrap_or(1);
    if nnz <= SATURATION_NNZ {
        return nnz;
    }
    let tail = integer_sqrt(nnz).saturating_sub(integer_sqrt(SATURATION_NNZ));

    SATURATION_NNZ.saturating_add(tail.saturating_mul(SUBLINEAR_SLOPE))
}

/// Sublinear nonzeros work-scaling anchor shared between presolve rounds and pass budgets.
#[must_use]
pub(crate) fn presolve_work_base(live_nnz: usize) -> u64 {
    effective_presolve_nnz(live_nnz)
}

/// Additive-floor plus sublinear work-unit budget for probing and cover passes.
#[must_use]
pub(crate) fn probing_work_budget_wu(
    live_nnz: usize,
    unfixed_bins: usize,
    effort_factor: u64,
) -> u64 {
    const PROBING_ADDITIVE_FLOOR_WU: u64 = 4_096;
    const PROBING_WU_PER_NNZ: u64 = 1;
    const PROBING_WU_PER_BIN: u64 = 2;

    let eff = effort_factor.max(1);
    let nnz_term = effective_presolve_nnz(live_nnz).saturating_mul(PROBING_WU_PER_NNZ);
    let bin_term = if unfixed_bins == 0 {
        0
    } else {
        effective_presolve_nnz(unfixed_bins).saturating_mul(PROBING_WU_PER_BIN)
    };
    let scaled = nnz_term.saturating_add(bin_term).saturating_mul(eff) / 16;

    PROBING_ADDITIVE_FLOOR_WU.saturating_add(scaled)
}

/// Non-decaying cumulative plus recent-window ROI pacing check (`spent_wu <= base_wu + yield_credit_wu`).
///
/// Bypasses ROI throttling when `probing_roi` is [`policy::Switch::Off`]. When active, permits
/// spending up to `base_wu + yield_credit_wu` without decaying early gains as attempts grow, while
/// stopping extended fruitless tails once `spent_wu - last_yield_wu` exceeds the recent window.
#[must_use]
pub(crate) fn roi_budget_allows(
    spent_wu: u64,
    base_wu: u64,
    yield_credit_wu: u64,
    last_yield_wu: u64,
    probing_roi: policy::Switch,
) -> bool {
    if probing_roi.is_off() {
        return true;
    }

    let allowed_wu = base_wu.saturating_add(yield_credit_wu);
    if spent_wu > allowed_wu {
        return false;
    }

    let tail_cap_wu = if yield_credit_wu == 0 {
        base_wu
    } else {
        base_wu.saturating_mul(2)
    };
    spent_wu.saturating_sub(last_yield_wu) <= tail_cap_wu
}

#[cfg(test)]
mod tests {
    use milp_core::{domain, problem};

    use crate::policy;
    use crate::presolve::math;

    #[test]
    fn outer_vs_inner_rounding_respects_integrality_and_sign() {
        assert_eq!(
            math::RowMath::round_implied_div(
                5,
                2,
                problem::column::Integrality::Integer,
                domain::Side::Upper
            ),
            Some(2)
        );
        assert_eq!(
            math::RowMath::round_implied_div(
                5,
                2,
                problem::column::Integrality::Continuous,
                domain::Side::Upper
            ),
            Some(3)
        );
        assert_eq!(
            math::RowMath::round_implied_div(
                5,
                2,
                problem::column::Integrality::Integer,
                domain::Side::Lower
            ),
            Some(3)
        );
        assert_eq!(
            math::RowMath::round_implied_div(
                5,
                2,
                problem::column::Integrality::Continuous,
                domain::Side::Lower
            ),
            Some(2)
        );
        assert_eq!(
            math::RowMath::round_implied_div(
                -3,
                -2,
                problem::column::Integrality::Continuous,
                domain::Side::Lower
            ),
            Some(1)
        );
        assert_eq!(
            math::RowMath::round_implied_div(
                -3,
                -2,
                problem::column::Integrality::Continuous,
                domain::Side::Upper
            ),
            Some(2)
        );
    }

    #[test]
    fn collect_implied_bounds_tightens_continuous_outer_and_binary_vub() {
        let boxes = vec![
            domain::Bounds::new(0, 100).unwrap(),
            domain::Bounds::new(0, 10).unwrap(),
            domain::Bounds::new(0, 1).unwrap(),
        ];
        let opens = vec![math::Open::default(); 3];
        let kinds = vec![
            problem::column::Integrality::Continuous,
            problem::column::Integrality::Integer,
            problem::column::Integrality::Integer,
        ];
        let cols = math::ColumnDomains {
            boxes: &boxes,
            opens: &opens,
            kinds: &kinds,
        };
        let mut out = Vec::new();

        // 2*x0 + x1 >= 3 with x1 <= 1 => 2*x0 >= 2 (if x1=1) -> x0 >= 1;
        // 2*x0 <= 3 (if x1=0 and upper=3) -> x0 <= ceil(3/2) = 2 (preserves x0 = 1.5).
        let terms_a = vec![(0_u32, 2_i64), (1_u32, 1_i64)];
        let boxes_tight_x1 = vec![
            domain::Bounds::new(0, 100).unwrap(),
            domain::Bounds::new(0, 1).unwrap(),
            domain::Bounds::new(0, 1).unwrap(),
        ];
        let cols_a = math::ColumnDomains {
            boxes: &boxes_tight_x1,
            opens: &opens,
            kinds: &kinds,
        };
        let span_a = math::Span::over(&terms_a, &boxes_tight_x1, &opens).unwrap();
        math::RowMath::collect_implied_bounds(&terms_a, Some(3), Some(3), span_a, cols_a, &mut out);
        assert!(out.contains(&math::ImpliedBound {
            col: 0,
            side: domain::Side::Lower,
            value: 1,
        }));
        assert!(out.contains(&math::ImpliedBound {
            col: 0,
            side: domain::Side::Upper,
            value: 2,
        }));

        // Once continuous x0 has lower >= 1, VUB row `x0 - 3049*y <= 0` forces y >= 1.
        let boxes_vub = vec![
            domain::Bounds::new(1, 100).unwrap(),
            domain::Bounds::new(0, 10).unwrap(),
            domain::Bounds::new(0, 1).unwrap(),
        ];
        let cols_vub = math::ColumnDomains {
            boxes: &boxes_vub,
            opens: &opens,
            kinds: &kinds,
        };
        let vub_terms = vec![(0_u32, 1_i64), (2_u32, -3049_i64)];
        let span_vub = math::Span::over(&vub_terms, &boxes_vub, &opens).unwrap();
        math::RowMath::collect_implied_bounds(
            &vub_terms,
            None,
            Some(0),
            span_vub,
            cols_vub,
            &mut out,
        );
        assert!(out.contains(&math::ImpliedBound {
            col: 2,
            side: domain::Side::Lower,
            value: 1,
        }));
        let _ = cols;
    }

    #[test]
    fn sublinear_presolve_and_probing_budgets_scale_smoothly_without_cliffs() {
        let nnz_ladder = [100_usize, 1_000, 10_000, 24_576, 24_577, 100_000, 500_000];
        let mut prev_base = 0_u64;
        let mut prev_probe = 0_u64;
        for &nnz in &nnz_ladder {
            let base = math::presolve_work_base(nnz);
            let bins = (nnz / 10).max(1);
            let probe = math::probing_work_budget_wu(nnz, bins, 16);
            assert!(base >= prev_base, "monotone base at nnz={nnz}");
            assert!(probe >= prev_probe, "monotone probe at nnz={nnz}");
            assert!(probe >= 4_096, "additive floor at nnz={nnz}");
            prev_base = base;
            prev_probe = probe;
        }

        // Exact linearity up to the knee and smooth continuity right across the knee.
        assert_eq!(math::presolve_work_base(100), 100);
        assert_eq!(math::presolve_work_base(10_000), 10_000);
        assert_eq!(math::presolve_work_base(24_576), 24_576);
        assert_eq!(math::presolve_work_base(24_577), 24_576);

        // Sublinear taper at 500_000 nnz and 48k binary columns (orders of magnitude below linear).
        let big_base = math::presolve_work_base(500_000);
        assert!(
            big_base < 80_000 && big_base > 40_000,
            "expected smooth sublinear base at 500k nnz, got {big_base}"
        );
        let big_probe = math::probing_work_budget_wu(500_000, 48_417, 16);
        assert!(
            big_probe < 150_000 && big_probe > 60_000,
            "expected tapered probing budget at 500k nnz / 48k bins, got {big_probe}"
        );
        assert_eq!(math::probing_work_budget_wu(100, 0, 16), 4_096 + 100);
    }

    #[test]
    fn roi_budget_allows_non_decaying_and_off_bypass_ladder() {
        for &base_wu in &[1_024_u64, 4_096, 16_384] {
            // Switch::Off always bypasses ROI throttling without a 0.75x haircut.
            for &spent in &[0_u64, base_wu, base_wu * 2, base_wu * 10] {
                assert!(math::roi_budget_allows(
                    spent,
                    base_wu,
                    0,
                    0,
                    policy::Switch::Off
                ));
            }

            // Switch::On allows the full 1.0x base budget with zero yield, then stops smoothly.
            assert!(math::roi_budget_allows(
                base_wu,
                base_wu,
                0,
                0,
                policy::Switch::On
            ));
            assert!(!math::roi_budget_allows(
                base_wu + 1,
                base_wu,
                0,
                0,
                policy::Switch::On
            ));

            // Earned yield credit never decays retroactively, while extended fruitless tails
            // still stop cleanly once `spent - last_yield_wu > 2 * base_wu`.
            let credit = base_wu * 4;
            let last_yield = base_wu;
            assert!(math::roi_budget_allows(
                last_yield + base_wu * 2,
                base_wu,
                credit,
                last_yield,
                policy::Switch::On
            ));
            assert!(!math::roi_budget_allows(
                last_yield + base_wu * 2 + 1,
                base_wu,
                credit,
                last_yield,
                policy::Switch::On
            ));
        }
    }
}
