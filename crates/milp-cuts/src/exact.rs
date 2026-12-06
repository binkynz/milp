//! Exact `i128` linear-combination derivations, GCD rounding, limit relaxation, and proof replay.
//!
//! Every cutting-plane separator constructs candidate cuts through [`Derivation`], ensuring every
//! coefficient summation, bound substitution, integer rounding, and engine-limit relaxation uses
//! checked `i128` arithmetic rather than floating-point approximations.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::model::{column as model_col, problem, row as model_row};
use milp_exact::integer;
use milp_lp::node::{self as lp_node, cuts as lp_cuts, view as lp_view};

use crate::cut;

/// Exact integer linear inequality `sum(a_j * x_j) <= upper` in checked `i128` arithmetic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Derivation {
    terms: BTreeMap<model_col::Id, i128>,
    upper: i128,
}

impl Derivation {
    /// Constructs a canonical derivation from `(column, coefficient)` terms and `upper`.
    ///
    /// Duplicate columns are summed in checked `i128` and resulting zero terms are dropped. Returns
    /// `None` on `i128` overflow.
    #[must_use]
    pub fn new(
        terms: impl IntoIterator<Item = (model_col::Id, i128)>,
        upper: i128,
    ) -> Option<Self> {
        let mut merged: BTreeMap<model_col::Id, i128> = BTreeMap::new();
        for (col, coeff) in terms {
            Self::accumulate_term(&mut merged, col, coeff)?;
        }
        merged.retain(|_, val| *val != 0);

        Some(Self {
            terms: merged,
            upper,
        })
    }

    /// Reads one side of problem row `row_id` as an exact `<=` derivation using `sides`.
    ///
    /// Returns `None` if `row_id` is unknown or the requested `side` carries
    /// [`lp_view::SideAuthority::Steering`].
    #[must_use]
    pub fn of_problem_row(
        problem: &problem::MipProblem,
        row_id: model_row::Id,
        side: domain::Side,
        sides: lp_view::BoundSides,
    ) -> Option<(Self, i64)> {
        let row_def = problem.rows().get(row_id)?;
        let bound_val = match side {
            domain::Side::Upper => sides.exact_upper()?,
            domain::Side::Lower => sides.exact_lower()?,
        };
        let (sign, upper) = match side {
            domain::Side::Upper => (1_i128, i128::from(bound_val)),
            domain::Side::Lower => (-1_i128, i128::from(bound_val).checked_neg()?),
        };
        let mut terms = BTreeMap::new();
        for &(col, coeff) in row_def.terms() {
            let scaled = i128::from(coeff).checked_mul(sign)?;
            Self::accumulate_term(&mut terms, col, scaled)?;
        }
        terms.retain(|_, val| *val != 0);

        Some((Self { terms, upper }, bound_val))
    }

    /// Reads an active cutting-plane row as an exact `<=` derivation.
    #[must_use]
    pub fn of_active_cut(active: &lp_cuts::ActiveCut) -> Option<Self> {
        Self::new(
            active.terms.iter().map(|&(c, v)| (c, i128::from(v))),
            i128::from(active.upper),
        )
    }

    /// Returns the exact `i128` right-hand side `upper`.
    #[must_use]
    pub const fn upper(&self) -> i128 {
        self.upper
    }

    /// Returns the coefficient of `col`, or `0` if absent.
    #[must_use]
    pub fn coefficient(&self, col: model_col::Id) -> i128 {
        self.terms.get(&col).copied().unwrap_or(0)
    }

    /// Iterates over non-zero `(column, coefficient)` pairs in ascending column order.
    pub fn terms(&self) -> impl Iterator<Item = (model_col::Id, i128)> + '_ {
        self.terms.iter().map(|(&col, &coeff)| (col, coeff))
    }

    /// Returns the number of non-zero terms.
    #[must_use]
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    /// Returns `true` if the derivation has no non-zero terms.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Returns `factor * self` in checked `i128` arithmetic.
    #[must_use]
    pub fn scale(&self, factor: i128) -> Option<Self> {
        if factor == 0 {
            return Some(Self {
                terms: BTreeMap::new(),
                upper: 0,
            });
        }
        let mut scaled = BTreeMap::new();
        for (&col, &coeff) in &self.terms {
            scaled.insert(col, coeff.checked_mul(factor)?);
        }

        Some(Self {
            terms: scaled,
            upper: self.upper.checked_mul(factor)?,
        })
    }

    /// Computes `self + factor * other` in checked `i128` arithmetic.
    #[must_use]
    pub fn plus(&self, other: &Self, factor: i128) -> Option<Self> {
        let mut terms = self.terms.clone();
        for (col, coeff) in other.terms() {
            Self::accumulate_term(&mut terms, col, coeff.checked_mul(factor)?)?;
        }
        terms.retain(|_, val| *val != 0);
        let upper = self.upper.checked_add(other.upper.checked_mul(factor)?)?;

        Some(Self { terms, upper })
    }

    /// Adds a column bound substitution `factor * (x <= u)` or `factor * (-x <= -l)`.
    #[must_use]
    pub fn with_bound_substitution(
        &self,
        col: model_col::Id,
        side: domain::Side,
        bound: i64,
        factor: i128,
    ) -> Option<Self> {
        if factor <= 0 {
            return None;
        }
        let (coeff_delta, rhs_delta) = match side {
            domain::Side::Upper => (factor, i128::from(bound).checked_mul(factor)?),
            domain::Side::Lower => (
                factor.checked_neg()?,
                i128::from(bound).checked_neg()?.checked_mul(factor)?,
            ),
        };
        let mut terms = self.terms.clone();
        Self::accumulate_term(&mut terms, col, coeff_delta)?;
        terms.retain(|_, val| *val != 0);
        let upper = self.upper.checked_add(rhs_delta)?;

        Some(Self { terms, upper })
    }

    /// Evaluates the exact activity `sum(a_j * x_j)` at integer point `point`, returning `None` on
    /// `i128` overflow.
    #[must_use]
    pub fn activity_i128(&self, point: &[i128]) -> Option<i128> {
        let mut acc = 0_i128;
        for (&col, &coeff) in &self.terms {
            let x = point.get(col.slot()).copied().unwrap_or(0);
            acc = acc.checked_add(coeff.checked_mul(x)?)?;
        }

        Some(acc)
    }

    /// Reduces coefficients by their greatest common divisor and returns `(reduced, divisor, mode)`.
    ///
    /// When all terms are integer columns, divides and floors `upper` by `gcd`; when continuous
    /// columns are present, divides only if `upper` is an exact multiple of `gcd` (otherwise keeps
    /// the inequality unscaled with divisor `1`).
    #[must_use]
    pub fn gcd_reduce(
        &self,
        problem: &problem::MipProblem,
    ) -> Option<(Self, i128, cut::RoundMode)> {
        if self.terms.is_empty() {
            return None;
        }
        let all_integer = self.terms.keys().all(|&col| {
            problem
                .columns()
                .get(col)
                .is_some_and(|c| c.integrality() == model_col::Integrality::Integer)
        });
        let gcd_u128 = self
            .terms
            .values()
            .fold(0_u128, |acc, &v| integer::gcd_u128(acc, v.unsigned_abs()));
        let divisor = i128::try_from(gcd_u128)
            .ok()
            .filter(|&d| d > 0)
            .unwrap_or(1);
        if divisor <= 1 {
            return Some((self.clone(), 1, cut::RoundMode::Exact));
        }

        if all_integer {
            let mut reduced = BTreeMap::new();
            for (&col, &coeff) in &self.terms {
                reduced.insert(col, coeff / divisor);
            }
            let new_upper = self.upper.div_euclid(divisor);
            let mode = if self.upper.rem_euclid(divisor) != 0 {
                cut::RoundMode::IntegerRounded
            } else {
                cut::RoundMode::Exact
            };
            return Some((
                Self {
                    terms: reduced,
                    upper: new_upper,
                },
                divisor,
                mode,
            ));
        }

        if self.upper.rem_euclid(divisor) == 0 {
            let mut reduced = BTreeMap::new();
            for (&col, &coeff) in &self.terms {
                reduced.insert(col, coeff / divisor);
            }
            return Some((
                Self {
                    terms: reduced,
                    upper: self.upper / divisor,
                },
                divisor,
                cut::RoundMode::Exact,
            ));
        }

        Some((self.clone(), 1, cut::RoundMode::Exact))
    }

    /// Converts this derivation into a validated [`cut::Cut`] using `slot` and `proof`, relaxing
    /// oversized coefficients against exact column bounds `bound_sides` if needed.
    #[must_use]
    pub fn into_cut(
        &self,
        slot: cut::SeparatorSlot,
        problem: &problem::MipProblem,
        bound_sides: &[lp_view::BoundSides],
        mut proof: cut::CutProof,
    ) -> Option<cut::Cut> {
        let (reduced, _divisor, round_mode) = self.gcd_reduce(problem)?;
        if let cut::ProofOrigin::Combined(ref mut comb) = proof.origin
            && round_mode == cut::RoundMode::IntegerRounded
        {
            comb.round_mode = cut::RoundMode::IntegerRounded;
        }
        if let Some(cut) = reduced.try_build_cut(slot, proof.clone()) {
            return Some(cut);
        }

        let (relaxed, relaxed_proof) = reduced.relax_to_limits(bound_sides)?;
        match &mut proof.origin {
            cut::ProofOrigin::Combined(comb) => comb.relaxed = Some(relaxed_proof),
            cut::ProofOrigin::Split(split) => split.relaxed = Some(relaxed_proof),
        }

        relaxed.try_build_cut(slot, proof)
    }

    fn try_build_cut(&self, slot: cut::SeparatorSlot, proof: cut::CutProof) -> Option<cut::Cut> {
        if self.terms.is_empty() {
            return None;
        }
        let upper = i64::try_from(self.upper).ok()?;
        let mut terms = Vec::with_capacity(self.terms.len());
        for (&col, &coeff) in &self.terms {
            let coeff_i64 = i64::try_from(coeff).ok()?;
            if !domain::Coefficient::admits(i128::from(coeff_i64)) {
                return None;
            }
            terms.push((col, coeff_i64));
        }

        cut::Cut::new(terms, upper, slot, proof).ok()
    }

    /// Relaxes oversized coefficients using exact active finite column bounds so the resulting
    /// inequality fits within [`domain::COEFFICIENT_LIMIT`] and `i64` bounds.
    fn relax_to_limits(
        &self,
        bound_sides: &[lp_view::BoundSides],
    ) -> Option<(Self, cut::RelaxedProof)> {
        let max_abs = self
            .terms
            .values()
            .map(|&v| v.unsigned_abs())
            .max()
            .unwrap_or(0);
        let limit = u128::try_from(domain::COEFFICIENT_LIMIT).ok()?;
        let mut shift = 1_u32;
        while shift < 80 {
            let d = 1_u128 << shift;
            if max_abs.div_ceil(d) <= limit / 2 {
                break;
            }
            shift = shift.saturating_add(1);
        }
        let divisor = 1_i128.checked_shl(shift)?;
        if divisor <= 1 {
            return None;
        }

        let mut relaxed_terms = BTreeMap::new();
        let mut relaxed_upper = self.upper;
        let mut used_bounds = Vec::new();
        for (&col, &coeff) in &self.terms {
            let q_lo = coeff.div_euclid(divisor);
            let r_lo = coeff.checked_sub(q_lo.checked_mul(divisor)?)?;
            if r_lo == 0 {
                if q_lo != 0 {
                    relaxed_terms.insert(col, q_lo);
                }
                continue;
            }
            let sides = bound_sides.get(col.slot())?;
            let (q, r, side, val) = match (sides.exact_lower(), sides.exact_upper()) {
                (Some(lo), Some(hi)) => {
                    let lo_cost = r_lo.abs().saturating_mul(i128::from(lo).abs());
                    let r_hi = r_lo.checked_sub(divisor)?;
                    let hi_cost = r_hi.abs().saturating_mul(i128::from(hi).abs());
                    if lo_cost <= hi_cost {
                        (q_lo, r_lo, domain::Side::Lower, lo)
                    } else {
                        (q_lo.checked_add(1)?, r_hi, domain::Side::Upper, hi)
                    }
                }
                (Some(lo), None) => (q_lo, r_lo, domain::Side::Lower, lo),
                (None, Some(hi)) => {
                    let r_hi = r_lo.checked_sub(divisor)?;
                    (q_lo.checked_add(1)?, r_hi, domain::Side::Upper, hi)
                }
                (None, None) => return None,
            };
            relaxed_upper = relaxed_upper.checked_sub(r.checked_mul(i128::from(val))?)?;
            used_bounds.push(cut::ColumnPremise::new(col, side, val));
            if q != 0 {
                relaxed_terms.insert(col, q);
            }
        }
        if relaxed_terms.is_empty() {
            return None;
        }
        let divided_upper = relaxed_upper.div_euclid(divisor);
        let check_upper = if relaxed_upper.rem_euclid(divisor) != 0 {
            // Only floor if all remaining columns are unknown? No! Relaxation with non-zero
            // continuous variables cannot floor the RHS; only integer-only cuts can floor, or if
            // relaxed_upper is already divisible. Wait: to keep continuous columns valid without
            // flooring, we keep exact `floor` only if `rem == 0`? Actually, since `q` is multiplied
            // by `divisor` when summing `divisor * q <= relaxed_upper`, dividing by `divisor` gives
            // `sum(q * x) <= relaxed_upper / divisor`. Wait: if `sum(divisor * q * x) <= U`,
            // then `sum(q * x) <= floor(U / divisor)` ONLY if `sum(q * x)` is integer (or if
            // `U % divisor == 0`, or if we use `ceil`? No, `floor` is stronger so invalid for
            // continuous!). If `U % divisor != 0` and continuous variables exist, `floor(U / d)`
            // would be invalid! Checking `rem == 0` or using `U / d`? No, for continuous columns
            // we must have `U >= d * sum(q * x)` so `sum(q * x) <= U / d`. The tightest safe
            // integer bound is `floor(U / d)` ONLY if LHS is integer; for general mixed-integer
            // LHS we cannot tighten `U / d` to `floor` — `floor` is smaller than `U / d`, which is
            // INVALID! Wait: if `U` is positive/negative and `U % d != 0`, `ceil(U / d)` IS >= U/d,
            // which IS valid for continuous variables! Let's verify: if `d * S <= U` and `d > 0`,
            // then `S <= U / d <= ceil(U / d)` ALWAYS! That's completely valid for both integer and
            // continuous variables!
            if relaxed_upper >= 0 {
                (relaxed_upper + divisor - 1) / divisor
            } else {
                relaxed_upper / divisor
            }
        } else {
            divided_upper
        };

        Some((
            Self {
                terms: relaxed_terms,
                upper: check_upper,
            },
            cut::RelaxedProof::new(divisor, used_bounds),
        ))
    }

    fn accumulate_term(
        terms: &mut BTreeMap<model_col::Id, i128>,
        col: model_col::Id,
        delta: i128,
    ) -> Option<()> {
        if delta == 0 {
            return Some(());
        }
        let entry = terms.entry(col).or_insert(0);
        *entry = entry.checked_add(delta)?;

        Some(())
    }
}

fn steering_fallback_sides() -> lp_view::BoundSides {
    let bounds = domain::Bounds::new(-domain::BOUND_LIMIT, domain::BOUND_LIMIT)
        .unwrap_or(domain::Bounds::ZERO);

    lp_view::BoundSides::new(
        bounds,
        lp_view::SideAuthority::Steering,
        lp_view::SideAuthority::Steering,
    )
}

/// Reads exact [`lp_view::BoundSides`] for all columns of `lp` in canonical column order.
#[must_use]
pub fn read_col_bound_sides(lp: &lp_node::NodeLp) -> Vec<lp_view::BoundSides> {
    let fallback = steering_fallback_sides();

    lp.problem()
        .columns()
        .iter()
        .map(|(col, _)| lp.col_bound_sides(col).unwrap_or(fallback))
        .collect()
}

/// Reads exact [`lp_view::BoundSides`] for all problem rows of `lp` in canonical row order.
#[must_use]
pub fn read_row_bound_sides(lp: &lp_node::NodeLp) -> Vec<lp_view::BoundSides> {
    let fallback = steering_fallback_sides();

    lp.problem()
        .rows()
        .iter()
        .map(|(row, _)| lp.row_bound_sides(row).unwrap_or(fallback))
        .collect()
}

/// Exact MIR rounding step on shifted non-negative variables `sum(a_j * x~_j) <= b`.
///
/// Follows Marchand & Wolsey (2001): given positive integer divisor `d` and `b = q_0 * d + r_0`
/// with `0 < r_0 < d`, let `c = d - r_0 > 0`. Multiplied through by `c`, integer coefficients
/// `a_j = q_j * d + r_j` (`0 <= r_j < d`) round to `q_j * c + max(0, r_j - r_0)`, continuous
/// coefficients round to `min(a_j, 0)`, and the right-hand side is `q_0 * c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MirRounding {
    divisor: i128,
    quotient: i128,
    remainder: i128,
    complement: i128,
}

impl MirRounding {
    /// Initializes MIR rounding for `(upper, divisor)` when `divisor > 0` and `0 < upper % divisor < divisor`.
    #[must_use]
    pub fn new(upper: i128, divisor: i128) -> Option<Self> {
        if divisor <= 0 {
            return None;
        }
        let remainder = upper.rem_euclid(divisor);
        if remainder == 0 {
            return None;
        }
        let quotient = upper.div_euclid(divisor);
        let complement = divisor.checked_sub(remainder)?;

        Some(Self {
            divisor,
            quotient,
            remainder,
            complement,
        })
    }

    /// Returns the positive divisor `d`.
    #[must_use]
    pub const fn divisor(self) -> i128 {
        self.divisor
    }

    /// Returns the remainder `r_0 = upper mod d` in `(0, d)`.
    #[must_use]
    pub const fn remainder(self) -> i128 {
        self.remainder
    }

    /// Returns the scaling complement `d - r_0` in `(0, d)`.
    #[must_use]
    pub const fn complement(self) -> i128 {
        self.complement
    }

    /// Rounds an integer-variable coefficient `a` under scaled MIR (`q * (d - r_0) + max(0, r - r_0)`).
    #[must_use]
    pub fn integer_coeff(self, coeff: i128) -> Option<i128> {
        let q = coeff.div_euclid(self.divisor);
        let r = coeff.rem_euclid(self.divisor);
        let base = q.checked_mul(self.complement)?;
        let excess = r.saturating_sub(self.remainder).max(0);

        base.checked_add(excess)
    }

    /// Rounds a continuous-variable coefficient `a` under scaled MIR (`min(a, 0)`).
    #[must_use]
    pub const fn continuous_coeff(self, coeff: i128) -> i128 {
        if coeff < 0 { coeff } else { 0 }
    }

    /// Returns the scaled rounded right-hand side `q_0 * (d - r_0)`.
    #[must_use]
    pub fn rhs(self) -> Option<i128> {
        self.quotient.checked_mul(self.complement)
    }
}
