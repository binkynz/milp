//! Exact `i128` linear-combination derivations, GCD rounding, limit relaxation, and proof replay.
//!
//! Every cutting-plane separator constructs candidate cuts through [`Derivation`], ensuring every
//! coefficient summation, bound substitution, integer rounding, and engine-limit relaxation uses
//! checked `i128` arithmetic rather than floating-point approximations.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::domain;
use milp_core::model::{column as model_col, problem, row as model_row};
use milp_core::space::{node as space_node, validity};
use milp_exact::integer;
use milp_lp::node::{self as lp_node, cuts as lp_cuts, view as lp_view};

use crate::cut;

/// Exact problem, bound-side, and lineage context passed when finalizing cuts with fallback VUB/VLB
/// substitution.
#[derive(Clone, Copy)]
pub(crate) struct FallbackContext<'a> {
    pub(crate) problem: &'a problem::MipProblem,
    pub(crate) bound_sides: &'a [lp_view::BoundSides],
    pub(crate) lineage: Option<&'a space_node::Lineage>,
}

/// Exact variable-bound substitution `(var <=/>= factor * binary + offset)` used to eliminate an
/// unbounded remainder column during power-of-two coefficient relaxation.
#[derive(Clone, Debug)]
pub(crate) struct RemainderSub {
    pub(crate) side: domain::Side,
    pub(crate) binary: model_col::Id,
    pub(crate) factor: i128,
    pub(crate) offset: i128,
    pub(crate) row_premises: Vec<(cut::RowPremise, i128)>,
    pub(crate) col_premises: Vec<(cut::ColumnPremise, i128)>,
    pub(crate) validity: validity::Validity,
}

struct SubstitutedRemainders {
    deriv: Derivation,
    extra_rows: Vec<(cut::RowPremise, i128)>,
    extra_cols: Vec<(cut::ColumnPremise, i128)>,
    validity: Option<validity::Validity>,
}

/// Exact integer linear inequality `sum(a_j * x_j) <= upper` in checked `i128` arithmetic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Derivation {
    terms: Arc<[(model_col::Id, i128)]>,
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
        let mut sorted: Vec<(model_col::Id, i128)> =
            terms.into_iter().filter(|&(_, v)| v != 0).collect();
        let terms = canonicalize_sorted_terms(&mut sorted)?;

        Some(Self { terms, upper })
    }

    /// Wraps already-canonical sorted non-zero `terms` and `upper` without reallocating.
    #[must_use]
    pub fn from_cached_terms(terms: Arc<[(model_col::Id, i128)]>, upper: i128) -> Self {
        Self { terms, upper }
    }

    /// Precomputes canonical sorted non-zero `(column, coefficient)` terms for one side of
    /// `row_id`, independent of the current right-hand side bound.
    #[must_use]
    pub fn canonical_row_terms(
        problem: &problem::MipProblem,
        row_id: model_row::Id,
        side: domain::Side,
    ) -> Option<Arc<[(model_col::Id, i128)]>> {
        let row_def = problem.rows().get(row_id)?;
        let sign = match side {
            domain::Side::Upper => 1_i128,
            domain::Side::Lower => -1_i128,
        };
        let mut sorted = Vec::with_capacity(row_def.terms().len());
        for &(col, coeff) in row_def.terms() {
            let scaled = i128::from(coeff).checked_mul(sign)?;
            if scaled != 0 {
                sorted.push((col, scaled));
            }
        }

        canonicalize_sorted_terms(&mut sorted)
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
        let bound_val = match side {
            domain::Side::Upper => sides.exact_upper()?,
            domain::Side::Lower => sides.exact_lower()?,
        };
        let upper = match side {
            domain::Side::Upper => i128::from(bound_val),
            domain::Side::Lower => i128::from(bound_val).checked_neg()?,
        };
        let terms = Self::canonical_row_terms(problem, row_id, side)?;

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
        match self.terms.binary_search_by_key(&col, |&(c, _)| c) {
            Ok(idx) => self.terms.get(idx).map_or(0, |&(_, v)| v),
            Err(_) => 0,
        }
    }

    /// Iterates over non-zero `(column, coefficient)` pairs in ascending column order.
    pub fn terms(&self) -> impl Iterator<Item = (model_col::Id, i128)> + '_ {
        self.terms.iter().copied()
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
                terms: Arc::from([]),
                upper: 0,
            });
        }
        let mut scaled = Vec::with_capacity(self.terms.len());
        for &(col, coeff) in self.terms.iter() {
            scaled.push((col, coeff.checked_mul(factor)?));
        }

        Some(Self {
            terms: Arc::from(scaled),
            upper: self.upper.checked_mul(factor)?,
        })
    }

    /// Computes `self + factor * other` in checked `i128` arithmetic.
    #[must_use]
    pub fn plus(&self, other: &Self, factor: i128) -> Option<Self> {
        let upper = self.upper.checked_add(other.upper.checked_mul(factor)?)?;
        if factor == 0 || other.terms.is_empty() {
            return Some(Self {
                terms: Arc::clone(&self.terms),
                upper,
            });
        }
        let mut merged = Vec::with_capacity(self.terms.len().saturating_add(other.terms.len()));
        let mut left = self.terms.iter().copied().peekable();
        let mut right = other.terms.iter().copied().peekable();
        while let (Some(&(lc, lv)), Some(&(rc, rv))) = (left.peek(), right.peek()) {
            match lc.cmp(&rc) {
                std::cmp::Ordering::Less => {
                    merged.push((lc, lv));
                    left.next();
                }
                std::cmp::Ordering::Greater => {
                    let scaled = rv.checked_mul(factor)?;
                    if scaled != 0 {
                        merged.push((rc, scaled));
                    }
                    right.next();
                }
                std::cmp::Ordering::Equal => {
                    let sum = lv.checked_add(rv.checked_mul(factor)?)?;
                    if sum != 0 {
                        merged.push((lc, sum));
                    }
                    left.next();
                    right.next();
                }
            }
        }
        merged.extend(left);
        for (rc, rv) in right {
            let scaled = rv.checked_mul(factor)?;
            if scaled != 0 {
                merged.push((rc, scaled));
            }
        }

        Some(Self {
            terms: Arc::from(merged),
            upper,
        })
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
        let upper = self.upper.checked_add(rhs_delta)?;
        let mut terms = Vec::with_capacity(self.terms.len().saturating_add(1));
        match self.terms.binary_search_by_key(&col, |&(c, _)| c) {
            Ok(idx) => {
                for (i, &(c, v)) in self.terms.iter().enumerate() {
                    if i == idx {
                        let sum = v.checked_add(coeff_delta)?;
                        if sum != 0 {
                            terms.push((c, sum));
                        }
                    } else {
                        terms.push((c, v));
                    }
                }
            }
            Err(ins) => {
                if let Some(prefix) = self.terms.get(..ins) {
                    terms.extend_from_slice(prefix);
                }
                terms.push((col, coeff_delta));
                if let Some(suffix) = self.terms.get(ins..) {
                    terms.extend_from_slice(suffix);
                }
            }
        }

        Some(Self {
            terms: Arc::from(terms),
            upper,
        })
    }

    /// Evaluates the exact activity `sum(a_j * x_j)` at integer point `point`, returning `None` on
    /// `i128` overflow.
    #[must_use]
    pub fn activity_i128(&self, point: &[i128]) -> Option<i128> {
        let mut acc = 0_i128;
        for &(col, coeff) in self.terms.iter() {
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
        let all_integer = self.terms.iter().all(|&(col, _)| {
            problem
                .columns()
                .get(col)
                .is_some_and(|c| c.integrality() == model_col::Integrality::Integer)
        });
        let gcd_u128 = self.terms.iter().fold(0_u128, |acc, &(_, v)| {
            integer::gcd_u128(acc, v.unsigned_abs())
        });
        let divisor = i128::try_from(gcd_u128)
            .ok()
            .filter(|&d| d > 0)
            .unwrap_or(1);
        if divisor <= 1 {
            return Some((self.clone(), 1, cut::RoundMode::Exact));
        }

        if all_integer {
            let mut reduced = Vec::with_capacity(self.terms.len());
            for &(col, coeff) in self.terms.iter() {
                reduced.push((col, coeff / divisor));
            }
            let new_upper = self.upper.div_euclid(divisor);
            let mode = if self.upper.rem_euclid(divisor) != 0 {
                cut::RoundMode::IntegerRounded
            } else {
                cut::RoundMode::Exact
            };
            return Some((
                Self {
                    terms: Arc::from(reduced),
                    upper: new_upper,
                },
                divisor,
                mode,
            ));
        }

        if self.upper.rem_euclid(divisor) == 0 {
            let mut reduced = Vec::with_capacity(self.terms.len());
            for &(col, coeff) in self.terms.iter() {
                reduced.push((col, coeff / divisor));
            }
            return Some((
                Self {
                    terms: Arc::from(reduced),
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
        proof: cut::CutProof,
    ) -> Option<cut::Cut> {
        self.build_cut_with_fallback(
            slot,
            FallbackContext {
                problem,
                bound_sides,
                lineage: None,
            },
            proof,
            |_, _| None,
        )
    }

    /// Relaxes and finalizes a cut, using `fallback` to substitute `(None, None)` remainder
    /// columns from exact VUB/VLB relations when needed to fit engine coefficient limits.
    pub(crate) fn build_cut_with_fallback(
        &self,
        slot: cut::SeparatorSlot,
        ctx: FallbackContext<'_>,
        mut proof: cut::CutProof,
        mut fallback: impl FnMut(model_col::Id, domain::Side) -> Option<RemainderSub>,
    ) -> Option<cut::Cut> {
        let (reduced, _divisor, round_mode) = self.gcd_reduce(ctx.problem)?;
        if let cut::ProofOrigin::Combined(ref mut comb) = proof.origin
            && round_mode == cut::RoundMode::IntegerRounded
        {
            comb.round_mode = cut::RoundMode::IntegerRounded;
        }
        if let Some(cut) = reduced.try_build_cut(slot, proof.clone()) {
            return Some(cut);
        }

        let limit = u128::try_from(domain::COEFFICIENT_LIMIT).ok()?;
        let (relaxed, relaxed_proof) = reduced.relax_to_cap_with(
            ctx.bound_sides,
            limit / 2,
            Some(&mut proof),
            ctx.lineage,
            &mut fallback,
        )?;
        match &mut proof.origin {
            cut::ProofOrigin::Combined(comb) => comb.relaxed = Some(relaxed_proof),
            cut::ProofOrigin::Split(split) => split.relaxed = Some(relaxed_proof),
        }

        relaxed.try_build_cut(slot, proof)
    }

    /// Eliminates coefficients smaller than `max_abs.div_ceil(max_dynamism)` using exact active
    /// column bounds so remaining coefficients satisfy `max_dynamism` without coarsening large
    /// terms.
    #[must_use]
    pub fn relax_tiny_terms(
        &self,
        bound_sides: &[lp_view::BoundSides],
        max_dynamism: u128,
    ) -> Option<(Self, Vec<(cut::ColumnPremise, i128)>)> {
        if self.terms.is_empty() || max_dynamism == 0 {
            return None;
        }
        let max_abs = self
            .terms
            .iter()
            .map(|&(_, v)| v.unsigned_abs())
            .max()
            .unwrap_or(0);
        let min_allowed = max_abs.div_ceil(max_dynamism).max(1);
        if min_allowed <= 1 {
            return None;
        }

        let mut kept = Vec::with_capacity(self.terms.len());
        let mut upper = self.upper;
        let mut used_bounds = Vec::new();
        for &(col, coeff) in self.terms.iter() {
            if coeff.unsigned_abs() < min_allowed
                && let Some(sides) = bound_sides.get(col.slot())
            {
                let bound_opt = if coeff > 0 {
                    sides.exact_lower().map(|lo| (domain::Side::Lower, lo))
                } else {
                    sides.exact_upper().map(|hi| (domain::Side::Upper, hi))
                };
                if let Some((side, bound)) = bound_opt {
                    upper = upper.checked_sub(coeff.checked_mul(i128::from(bound))?)?;
                    used_bounds.push((
                        cut::ColumnPremise::new(col, side, bound),
                        coeff.checked_abs()?,
                    ));
                    continue;
                }
            }
            kept.push((col, coeff));
        }
        if used_bounds.is_empty() || kept.is_empty() {
            return None;
        }

        Some((
            Self {
                terms: Arc::from(kept),
                upper,
            },
            used_bounds,
        ))
    }

    /// Relaxes coefficients by a power-of-two divisor so the resulting cut's dynamism does not
    /// exceed `max_dynamism` and fits within [`domain::COEFFICIENT_LIMIT`].
    #[must_use]
    pub fn into_cut_bounded_dynamism(
        &self,
        slot: cut::SeparatorSlot,
        problem: &problem::MipProblem,
        bound_sides: &[lp_view::BoundSides],
        proof: cut::CutProof,
        max_dynamism: u128,
    ) -> Option<cut::Cut> {
        self.build_cut_bounded_dynamism_with_fallback(
            slot,
            FallbackContext {
                problem,
                bound_sides,
                lineage: None,
            },
            proof,
            max_dynamism,
            |_, _| None,
        )
    }

    /// Relaxes and finalizes a dynamism-bounded cut, using `fallback` to substitute `(None, None)`
    /// remainder columns from exact VUB/VLB relations when needed.
    pub(crate) fn build_cut_bounded_dynamism_with_fallback(
        &self,
        slot: cut::SeparatorSlot,
        ctx: FallbackContext<'_>,
        mut proof: cut::CutProof,
        max_dynamism: u128,
        mut fallback: impl FnMut(model_col::Id, domain::Side) -> Option<RemainderSub>,
    ) -> Option<cut::Cut> {
        let (reduced, _divisor, round_mode) = self.gcd_reduce(ctx.problem)?;
        if let cut::ProofOrigin::Combined(ref mut comb) = proof.origin
            && round_mode == cut::RoundMode::IntegerRounded
        {
            comb.round_mode = cut::RoundMode::IntegerRounded;
        }
        if let Some(cut) = reduced.try_build_cut(slot, proof.clone())
            && cut.dynamism().is_some_and(|d| d <= max_dynamism)
        {
            return Some(cut);
        }

        let limit = u128::try_from(domain::COEFFICIENT_LIMIT).ok()?;
        let cap = max_dynamism.min(limit / 2);
        if cap == 0 {
            return None;
        }
        let (relaxed, relaxed_proof) = reduced.relax_to_cap_with(
            ctx.bound_sides,
            cap,
            Some(&mut proof),
            ctx.lineage,
            &mut fallback,
        )?;
        match &mut proof.origin {
            cut::ProofOrigin::Combined(comb) => comb.relaxed = Some(relaxed_proof),
            cut::ProofOrigin::Split(split) => split.relaxed = Some(relaxed_proof),
        }

        relaxed
            .try_build_cut(slot, proof)
            .filter(|c| c.dynamism().is_some_and(|d| d <= max_dynamism))
    }

    fn try_build_cut(&self, slot: cut::SeparatorSlot, proof: cut::CutProof) -> Option<cut::Cut> {
        if self.terms.is_empty() {
            return None;
        }
        let upper = i64::try_from(self.upper).ok()?;
        let mut terms = Vec::with_capacity(self.terms.len());
        for &(col, coeff) in self.terms.iter() {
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
    #[cfg(test)]
    fn relax_to_limits(
        &self,
        bound_sides: &[lp_view::BoundSides],
    ) -> Option<(Self, cut::RelaxedProof)> {
        let limit = u128::try_from(domain::COEFFICIENT_LIMIT).ok()?;

        self.relax_to_cap(bound_sides, limit / 2)
    }

    #[cfg(test)]
    fn relax_to_cap(
        &self,
        bound_sides: &[lp_view::BoundSides],
        cap: u128,
    ) -> Option<(Self, cut::RelaxedProof)> {
        self.relax_to_cap_with(bound_sides, cap, None, None, &mut |_, _| None)
    }

    fn relax_to_cap_with(
        &self,
        bound_sides: &[lp_view::BoundSides],
        cap: u128,
        mut proof: Option<&mut cut::CutProof>,
        lineage: Option<&space_node::Lineage>,
        fallback: &mut impl FnMut(model_col::Id, domain::Side) -> Option<RemainderSub>,
    ) -> Option<(Self, cut::RelaxedProof)> {
        let max_abs = self
            .terms
            .iter()
            .map(|&(_, v)| v.unsigned_abs())
            .max()
            .unwrap_or(0);
        if cap == 0 {
            return None;
        }
        let mut start_shift = 1_u32;
        while start_shift < 80 {
            let d = 1_u128 << start_shift;
            if max_abs.div_ceil(d) <= cap {
                break;
            }
            start_shift = start_shift.saturating_add(1);
        }

        for shift in start_shift..80 {
            let Some(divisor) = 1_i128.checked_shl(shift) else {
                break;
            };
            if divisor <= 1 {
                continue;
            }
            let Some(sub_res) = self.substitute_unbounded_remainders(
                bound_sides,
                divisor,
                proof.as_deref(),
                lineage,
                fallback,
            ) else {
                continue;
            };
            let Some((relaxed, rel_proof)) =
                sub_res.deriv.relax_bounded_only(bound_sides, cap, divisor)
            else {
                continue;
            };
            if let Some(p) = proof.as_deref_mut() {
                if let cut::ProofOrigin::Combined(ref mut comb) = p.origin {
                    let scale = comb.divisor.max(1);
                    for (rp, w) in sub_res.extra_rows {
                        let scaled = w.checked_mul(scale)?;
                        comb.rows.push((rp, scaled));
                    }
                    for (cp, w) in sub_res.extra_cols {
                        let scaled = w.checked_mul(scale)?;
                        comb.columns.push((cp, scaled));
                    }
                } else if !sub_res.extra_rows.is_empty() || !sub_res.extra_cols.is_empty() {
                    continue;
                }
                if let Some(val) = sub_res.validity {
                    p.validity = val;
                }
            }
            return Some((relaxed, rel_proof));
        }

        None
    }

    fn substitute_unbounded_remainders(
        &self,
        bound_sides: &[lp_view::BoundSides],
        divisor: i128,
        proof: Option<&cut::CutProof>,
        lineage: Option<&space_node::Lineage>,
        fallback: &mut impl FnMut(model_col::Id, domain::Side) -> Option<RemainderSub>,
    ) -> Option<SubstitutedRemainders> {
        let needs_sub = self.terms.iter().any(|&(col, coeff)| {
            coeff.rem_euclid(divisor) != 0
                && bound_sides
                    .get(col.slot())
                    .is_some_and(|s| s.exact_lower().is_none() && s.exact_upper().is_none())
        });
        if !needs_sub {
            return Some(SubstitutedRemainders {
                deriv: self.clone(),
                extra_rows: Vec::new(),
                extra_cols: Vec::new(),
                validity: proof.map(|p| p.validity),
            });
        }
        let proof_ref = proof?;
        if !matches!(proof_ref.origin, cut::ProofOrigin::Combined(_)) {
            return None;
        }

        let mut working_terms: BTreeMap<model_col::Id, i128> = self.terms.iter().copied().collect();
        let mut working_upper = self.upper;
        let mut extra_rows = Vec::new();
        let mut extra_cols = Vec::new();
        let mut joined_validity = proof_ref.validity;

        for &(col, coeff) in self.terms.iter() {
            let sides = bound_sides.get(col.slot())?;
            if sides.exact_lower().is_some() || sides.exact_upper().is_some() {
                continue;
            }
            let r_lo = coeff.rem_euclid(divisor);
            if r_lo == 0 {
                continue;
            }
            let r_hi = r_lo.checked_sub(divisor)?;
            let sub = fallback(col, domain::Side::Upper)
                .or_else(|| fallback(col, domain::Side::Lower))?;
            let bin_sides = bound_sides.get(sub.binary.slot())?;
            if bin_sides.exact_lower().is_none() && bin_sides.exact_upper().is_none() {
                return None;
            }
            let next_val = match lineage {
                Some(lin) => joined_validity.join_along(sub.validity, lin),
                None => joined_validity.join(sub.validity),
            }?;
            joined_validity = next_val;

            let (weight, target_coeff, bin_delta, upper_delta) = match sub.side {
                domain::Side::Upper => {
                    // Add `(-r_hi) * (col - factor * bin <= offset)` -> col moves by `-r_hi` to `(q_lo+1)*divisor`.
                    let w = r_hi.checked_neg()?;
                    let tc = coeff.checked_add(w)?;
                    let bd = r_hi.checked_mul(sub.factor)?;
                    let ud = w.checked_mul(sub.offset)?;
                    (w, tc, bd, ud)
                }
                domain::Side::Lower => {
                    // Add `r_lo * (-col + factor * bin <= -offset)` -> col moves by `-r_lo` to `q_lo*divisor`.
                    let w = r_lo;
                    let tc = coeff.checked_sub(w)?;
                    let bd = w.checked_mul(sub.factor)?;
                    let ud = w.checked_mul(sub.offset)?.checked_neg()?;
                    (w, tc, bd, ud)
                }
            };
            if target_coeff == 0 {
                working_terms.remove(&col);
            } else {
                working_terms.insert(col, target_coeff);
            }
            if bin_delta != 0 {
                let entry = working_terms.entry(sub.binary).or_insert(0);
                *entry = entry.checked_add(bin_delta)?;
                if *entry == 0 {
                    working_terms.remove(&sub.binary);
                }
            }
            working_upper = working_upper.checked_add(upper_delta)?;
            for (rp, rw) in sub.row_premises {
                extra_rows.push((rp, rw.checked_mul(weight)?));
            }
            for (cp, cw) in sub.col_premises {
                extra_cols.push((cp, cw.checked_mul(weight)?));
            }
        }

        let mut sorted: Vec<(model_col::Id, i128)> = working_terms.into_iter().collect();
        let terms = canonicalize_sorted_terms(&mut sorted)?;
        if terms.is_empty() {
            return None;
        }
        Some(SubstitutedRemainders {
            deriv: Self {
                terms,
                upper: working_upper,
            },
            extra_rows,
            extra_cols,
            validity: Some(joined_validity),
        })
    }

    fn relax_bounded_only(
        &self,
        bound_sides: &[lp_view::BoundSides],
        cap: u128,
        divisor: i128,
    ) -> Option<(Self, cut::RelaxedProof)> {
        let cap_i128 = i128::try_from(cap).ok()?;
        let mut relaxed_terms = Vec::with_capacity(self.terms.len());
        let mut relaxed_upper = self.upper;
        let mut used_bounds = Vec::new();
        for &(col, coeff) in self.terms.iter() {
            let q_lo = coeff.div_euclid(divisor);
            let r_lo = coeff.checked_sub(q_lo.checked_mul(divisor)?)?;
            if r_lo == 0 {
                if q_lo != 0 {
                    if q_lo.abs() > cap_i128 {
                        return None;
                    }
                    relaxed_terms.push((col, q_lo));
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
                if q.abs() > cap_i128 {
                    return None;
                }
                relaxed_terms.push((col, q));
            }
        }
        if relaxed_terms.is_empty() {
            return None;
        }
        let divided_upper = relaxed_upper.div_euclid(divisor);
        let check_upper = if relaxed_upper.rem_euclid(divisor) != 0 {
            divided_upper.checked_add(1)?
        } else {
            divided_upper
        };

        Some((
            Self {
                terms: Arc::from(relaxed_terms),
                upper: check_upper,
            },
            cut::RelaxedProof::new(divisor, used_bounds),
        ))
    }
}

fn canonicalize_sorted_terms(
    sorted: &mut Vec<(model_col::Id, i128)>,
) -> Option<Arc<[(model_col::Id, i128)]>> {
    sorted.sort_by_key(|&(col, _)| col);
    let mut write = 0_usize;
    for read in 0..sorted.len() {
        let Some(&(col, coeff)) = sorted.get(read) else {
            continue;
        };
        if coeff == 0 {
            continue;
        }
        if write > 0
            && let Some((prev_col, prev_coeff)) = sorted.get_mut(write - 1)
            && *prev_col == col
        {
            *prev_coeff = prev_coeff.checked_add(coeff)?;
            if *prev_coeff == 0 {
                write -= 1;
            }
            continue;
        }
        if let Some(slot) = sorted.get_mut(write) {
            *slot = (col, coeff);
        }
        write += 1;
    }
    sorted.truncate(write);

    Some(Arc::from(sorted.as_slice()))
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

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::model::{builder, column as model_col};
    use milp_lp::node::view as lp_view;

    use crate::exact;

    #[test]
    fn relax_to_limits_handles_near_i128_max_upper_without_overflow() {
        let mut b = builder::Builder::new();
        let x0 = b
            .add_column(
                model_col::Column::bounded(0, 100, model_col::Integrality::Integer).unwrap(),
            )
            .unwrap();
        let x1 = b
            .add_column(
                model_col::Column::bounded(0, 100, model_col::Integrality::Integer).unwrap(),
            )
            .unwrap();
        let _mip = b.build();
        let bounds = domain::Bounds::new(0, 100).unwrap();
        let sides = vec![
            lp_view::BoundSides::new(
                bounds,
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
            lp_view::BoundSides::new(
                bounds,
                lp_view::SideAuthority::Exact,
                lp_view::SideAuthority::Exact,
            ),
        ];

        let large_coeff = i128::from(domain::COEFFICIENT_LIMIT) * 2 + 1;
        let deriv = exact::Derivation::new([(x0, large_coeff), (x1, 1)], i128::MAX - 1)
            .expect("valid derivation");

        let (relaxed, proof) = deriv
            .relax_to_limits(&sides)
            .expect("near-i128::MAX upper must relax without overflow");
        assert!(proof.divisor > 1);
        assert!(relaxed.upper() > 0);
        assert!(relaxed.upper() < i128::MAX);
    }
}
