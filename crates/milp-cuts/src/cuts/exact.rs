//! Exact integer arithmetic, bound-side views, Chvátal-Gomory / MIR rounding, and dynamism repair.
//!
//! All bound deduction, scaling, rounding, and tiny-term relaxation here operates strictly in
//! checked `i128` arithmetic (promoting only through exact [`integer`] GCD/LCM routines) so cut
//! validity never rests on floating-point tolerances.
//!
//! # References
//!
//! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve
//!   MIPs. Operations Research 49(3):363-371.
//! - George L. Nemhauser, Laurence A. Wolsey (1988). Integer and Combinatorial Optimization.
//!   Wiley, New York.

use std::collections::BTreeMap;

use milp_core::problem::{self, column, constraint};
use milp_core::space::{node as space_node, validity};
use milp_core::{domain, row_origin};
use milp_exact::integer;
use milp_model::kernel::model as kernel_model;
use milp_model::kernel::{cut, cut_proof as pf};
use milp_model::lp_bridge::session;
use milp_model::policy;

/// Exact problem, bound-side, lineage, and certification context for fallback cut finalization.
#[derive(Clone, Copy)]
pub(crate) struct FallbackContext<'a> {
    pub(crate) problem: &'a problem::Problem,
    pub(crate) bound_sides: &'a [BoundSides],
    pub(crate) lineage: Option<&'a space_node::Lineage>,
    pub(crate) certified: policy::CertifiedMode,
}

/// Exact variable-bound substitution (`var <=/>= factor * binary + offset`) used to absorb an
/// unbounded remainder column during power-of-two coefficient relaxation.
#[derive(Clone, Debug)]
pub(crate) struct RemainderSub {
    pub(crate) side: domain::Side,
    pub(crate) binary: column::Id,
    pub(crate) factor: i128,
    pub(crate) offset: i128,
    pub(crate) row_premises: Vec<(pf::RowPremise, i128)>,
    pub(crate) col_premises: Vec<(pf::ColumnPremise, i128)>,
    pub(crate) validity: validity::Validity,
}

struct SubstitutedRemainders {
    deriv: Derivation,
    extra_rows: Vec<(pf::RowPremise, i128)>,
    extra_cols: Vec<(pf::ColumnPremise, i128)>,
    validity: Option<validity::Validity>,
}

/// Origin authority distinguishing exact model/branch bounds from floating steering bounds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SideAuthority {
    /// Bound side is an exact mathematical constraint valid in the current scope.
    Exact,
    /// Bound side is an artificial steering guard used only to keep LP bases bounded.
    Steering,
}

/// Finite LP bounds paired with independent lower/upper mathematical exactness flags.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BoundSides {
    /// Underlying finite box bounds.
    pub bounds: domain::Bounds,
    /// Authority of the lower bound side.
    pub lower_auth: SideAuthority,
    /// Authority of the upper bound side.
    pub upper_auth: SideAuthority,
}

impl BoundSides {
    /// Constructs [`BoundSides`] with explicit authorities for lower and upper bounds.
    #[must_use]
    pub const fn new(
        bounds: domain::Bounds,
        lower_auth: SideAuthority,
        upper_auth: SideAuthority,
    ) -> Self {
        Self {
            bounds,
            lower_auth,
            upper_auth,
        }
    }

    /// Constructs exact column [`BoundSides`] directly from a problem column definition.
    #[must_use]
    pub fn from_column(col: &column::Column) -> Self {
        let lo_auth = if col.lower().is_free() {
            SideAuthority::Steering
        } else {
            SideAuthority::Exact
        };
        let hi_auth = if col.upper().is_free() {
            SideAuthority::Steering
        } else {
            SideAuthority::Exact
        };
        let lo = col.lower().finite().unwrap_or(-domain::BOUND_LIMIT);
        let hi = col.upper().finite().unwrap_or(domain::BOUND_LIMIT);
        let bounds = domain::Bounds::new(lo.min(hi), lo.max(hi)).unwrap_or_else(|_| {
            domain::Bounds::new(-domain::BOUND_LIMIT, domain::BOUND_LIMIT)
                .unwrap_or(domain::Bounds::ZERO)
        });

        Self {
            bounds,
            lower_auth: lo_auth,
            upper_auth: hi_auth,
        }
    }

    /// Constructs exact row [`BoundSides`] from a canonical problem linear constraint.
    #[must_use]
    pub fn from_linear_constraint(lin: &constraint::LinearConstraint) -> Self {
        let (lo_opt, hi_opt) = lin.range().bounds();
        let lo_auth = if lo_opt.is_some() {
            SideAuthority::Exact
        } else {
            SideAuthority::Steering
        };
        let hi_auth = if hi_opt.is_some() {
            SideAuthority::Exact
        } else {
            SideAuthority::Steering
        };
        let lo = lo_opt.unwrap_or(-domain::BOUND_LIMIT);
        let hi = hi_opt.unwrap_or(domain::BOUND_LIMIT);
        let bounds = domain::Bounds::new(lo.min(hi), lo.max(hi)).unwrap_or_else(|_| {
            domain::Bounds::new(-domain::BOUND_LIMIT, domain::BOUND_LIMIT)
                .unwrap_or(domain::Bounds::ZERO)
        });

        Self {
            bounds,
            lower_auth: lo_auth,
            upper_auth: hi_auth,
        }
    }

    /// Returns the finite exact lower bound when `lower_auth == SideAuthority::Exact`.
    #[must_use]
    pub const fn exact_lower(&self) -> Option<i64> {
        match self.lower_auth {
            SideAuthority::Exact => Some(self.bounds.lower()),
            SideAuthority::Steering => None,
        }
    }

    /// Returns the finite exact upper bound when `upper_auth == SideAuthority::Exact`.
    #[must_use]
    pub const fn exact_upper(&self) -> Option<i64> {
        match self.upper_auth {
            SideAuthority::Exact => Some(self.bounds.upper()),
            SideAuthority::Steering => None,
        }
    }
}

/// Reads exact column bound sides directly from canonical `problem` definitions.
#[must_use]
pub fn read_col_bound_sides(problem: &problem::Problem) -> Vec<BoundSides> {
    problem
        .columns()
        .iter()
        .map(|(_, col)| BoundSides::from_column(col))
        .collect()
}

/// Reads exact linear-row bound sides indexed by `constraint::Id::slot()` for all problem
/// constraints (non-linear slots receive steering-only unbounded sides).
#[must_use]
pub fn read_row_bound_sides(problem: &problem::Problem) -> Vec<BoundSides> {
    let steer_bounds = domain::Bounds::new(-domain::BOUND_LIMIT, domain::BOUND_LIMIT)
        .unwrap_or(domain::Bounds::ZERO);
    let default_side = BoundSides::new(
        steer_bounds,
        SideAuthority::Steering,
        SideAuthority::Steering,
    );

    problem
        .constraints()
        .iter()
        .map(|(_, con)| match con.kind() {
            constraint::ConstraintKind::Linear(lin) => BoundSides::from_linear_constraint(lin),
            _ => default_side,
        })
        .collect()
}

/// Reads column bound sides from a live [`session::LpSession`], preserving original free-side
/// [`SideAuthority::Steering`] markers while incorporating exact local branching tightenings.
#[must_use]
pub fn read_session_col_bound_sides(
    problem: &problem::Problem,
    lp_session: &session::LpSession,
) -> Vec<BoundSides> {
    problem
        .columns()
        .iter()
        .map(|(col_id, col)| {
            let base = BoundSides::from_column(col);
            let Some(live) = lp_session.column_bounds(col_id) else {
                return base;
            };
            let lo_auth = if base.lower_auth == SideAuthority::Exact
                || (col.lower().is_free() && live.lower() > -domain::BOUND_LIMIT)
            {
                SideAuthority::Exact
            } else {
                SideAuthority::Steering
            };
            let hi_auth = if base.upper_auth == SideAuthority::Exact
                || (col.upper().is_free() && live.upper() < domain::BOUND_LIMIT)
            {
                SideAuthority::Exact
            } else {
                SideAuthority::Steering
            };
            BoundSides::new(live, lo_auth, hi_auth)
        })
        .collect()
}

/// Reads live [`session::LpSession`] linear-row bounds alongside global [`problem::Problem`]
/// constraint authorities.
#[must_use]
pub fn read_session_row_bound_sides(
    problem: &problem::Problem,
    lp_session: &session::LpSession,
) -> Vec<BoundSides> {
    let mut sides = read_row_bound_sides(problem);
    let mut linear_idx = 0_usize;
    for (cid, con) in problem.constraints().iter() {
        if let constraint::ConstraintKind::Linear(_) = con.kind() {
            if let Some(live) = lp_session.linear_row_bounds(linear_idx)
                && let Some(dst) = sides.get_mut(cid.slot())
            {
                dst.bounds = live;
            }
            linear_idx = linear_idx.saturating_add(1);
        }
    }

    sides
}

/// Bound complementation direction rewriting `x` as `lo + s` (`Lower`) or `hi - s` (`Upper`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Shift {
    /// Non-negative slack above lower bound: `s = x - lo >= 0`.
    Lower(i64),
    /// Non-negative slack below upper bound: `s = hi - x >= 0`.
    Upper(i64),
}

impl Shift {
    /// Chooses whichever finite bound sits closer to LP point `val` (breaking ties by `Lower`).
    #[must_use]
    pub fn nearer(lower: i64, upper: i64, val: f64) -> Self {
        let d_lo = (val - (lower as f64)).abs();
        let d_hi = ((upper as f64) - val).abs();
        if d_hi + 1e-9 < d_lo {
            Self::Upper(upper)
        } else {
            Self::Lower(lower)
        }
    }

    /// Rewrites `coeff * x` into `(slack_coeff, constant_offset)` with `coeff * x = slack_coeff * s + constant_offset`.
    #[must_use]
    pub fn apply(self, coeff: i128) -> Option<(i128, i128)> {
        match self {
            Self::Lower(lo) => Some((coeff, coeff.checked_mul(i128::from(lo))?)),
            Self::Upper(hi) => Some((coeff.checked_neg()?, coeff.checked_mul(i128::from(hi))?)),
        }
    }

    /// Reverses shift on rounded coefficient `rounded * s` back to `(x_coeff, constant_offset)`.
    #[must_use]
    pub fn restore(self, rounded: i128) -> Option<(i128, i128)> {
        match self {
            Self::Lower(lo) => {
                let c = rounded.checked_mul(i128::from(lo))?.checked_neg()?;
                Some((rounded, c))
            }
            Self::Upper(hi) => {
                let c = rounded.checked_mul(i128::from(hi))?;
                Some((rounded.checked_neg()?, c))
            }
        }
    }

    /// Records the exact [`pf::ColumnPremise`] witness justifying `s >= 0`.
    #[must_use]
    pub const fn premise(self, column: column::Id) -> pf::ColumnPremise {
        match self {
            Self::Lower(lo) => pf::ColumnPremise::new(column, domain::Side::Lower, lo),
            Self::Upper(hi) => pf::ColumnPremise::new(column, domain::Side::Upper, hi),
        }
    }
}

/// Sort comparisons paid for by one [`milp_core::clock::CounterFamily::Cut`] operation.
///
/// A Cut operation prices one term-level step of exact cut assembly (a checked `i128`
/// multiply-add plus its bookkeeping). One comparison-and-move level of a stable sort, or one
/// level of an ordered-map descent, over `(column, i128)` terms costs about a sixteenth of that:
/// roughly `1.5` to `2.5` ns per element per `log2` level for the sort and about `4` ns for the
/// map, against the `25` to `90` ns per Cut operation that the separators average under the
/// default family weights.
const SORT_COMPARISONS_PER_CUT_OP: u64 = 16;

/// Deterministic Cut-operation count for canonicalizing `len` raw `(column, coeff)` terms into a
/// [`Derivation`]: one operation per term for the adjacent-merge sweep, plus the
/// `len * ceil(log2 len)` comparisons of the sort priced at
/// `1 / SORT_COMPARISONS_PER_CUT_OP` operation each (at least `1` in total).
///
/// Callers charge this count in [`milp_core::clock::CounterFamily::Cut`] units right where they
/// build a derivation from `len` raw terms, so exact cut assembly is priced by the data it
/// touches instead of by the separator's candidate count. Pricing each comparison as a whole
/// Cut operation would bill a pass several times its cost and starve the separator inside its
/// family budget.
#[must_use]
pub fn merge_ops(len: usize) -> u64 {
    let n = u64::try_from(len).unwrap_or(u64::MAX).max(1);
    let log2_ceil = u64::from(u64::BITS - n.saturating_sub(1).leading_zeros()).max(1);
    n.saturating_add(
        n.saturating_mul(log2_ceil)
            .div_ceil(SORT_COMPARISONS_PER_CUT_OP),
    )
}

// Sorts `raw_terms` by column (stable, so duplicate columns accumulate in input order and
// overflow behaves exactly like an ordered map fold), merges adjacent duplicates with checked
// addition, and drops zero coefficients. Input that is already column-sorted costs one linear
// pass. Returns `None` on coefficient overflow.
fn merge_sorted_terms(mut raw_terms: Vec<(column::Id, i128)>) -> Option<Vec<(column::Id, i128)>> {
    raw_terms.retain(|&(_, c)| c != 0);
    raw_terms.sort_by_key(|&(col, _)| col);
    let mut merged: Vec<(column::Id, i128)> = Vec::with_capacity(raw_terms.len());
    for (col, coeff) in raw_terms {
        match merged.last_mut() {
            Some((last_col, last_coeff)) if *last_col == col => {
                *last_coeff = last_coeff.checked_add(coeff)?;
            }
            _ => merged.push((col, coeff)),
        }
    }
    merged.retain(|&(_, c)| c != 0);
    Some(merged)
}

/// Canonicalized sparse integer linear inequality `sum_j a_j x_j <= upper` ready for proof/cut assembly.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Derivation {
    terms: Vec<(column::Id, i128)>,
    upper: i128,
}

impl Derivation {
    /// Canonicalizes duplicate columns, drops zero terms, and normalizes primitive GCD across
    /// non-zero integer coefficients and `upper`.
    #[must_use]
    pub fn new(raw_terms: Vec<(column::Id, i128)>, upper: i128) -> Option<Self> {
        let terms = merge_sorted_terms(raw_terms)?;
        if terms.is_empty() {
            return None;
        }

        let mut g = upper.unsigned_abs();
        for &(_, c) in &terms {
            if g == 1 {
                break;
            }
            g = integer::gcd_u128(g, c.unsigned_abs());
        }
        let Ok(div) = i128::try_from(g) else {
            return Some(Self { terms, upper });
        };
        if div > 1 && upper.rem_euclid(div) == 0 {
            let scaled_terms = terms.into_iter().map(|(c, v)| (c, v / div)).collect();
            let scaled_upper = upper / div;
            Some(Self {
                terms: scaled_terms,
                upper: scaled_upper,
            })
        } else {
            Some(Self { terms, upper })
        }
    }

    /// Builds a unnormalized integer inequality directly from sorted non-empty `(column, coeff)` pairs.
    #[must_use]
    pub fn raw_exact(raw_terms: Vec<(column::Id, i128)>, upper: i128) -> Option<Self> {
        let terms = merge_sorted_terms(raw_terms)?;

        (!terms.is_empty()).then_some(Self { terms, upper })
    }

    /// Returns canonical `(column::Id, i128)` terms.
    pub fn terms(&self) -> impl Iterator<Item = (column::Id, i128)> + '_ {
        self.terms.iter().copied()
    }

    /// Returns the number of non-zero terms.
    #[must_use]
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    /// Returns `true` when there are no non-zero terms.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Returns exact right-hand side `upper`.
    #[must_use]
    pub const fn upper(&self) -> i128 {
        self.upper
    }

    /// Returns `weight * self` for `weight > 0`.
    #[must_use]
    pub fn scale(&self, weight: i128) -> Option<Self> {
        if weight <= 0 {
            return None;
        }
        let mut out = Vec::with_capacity(self.terms.len());
        for &(col, coeff) in &self.terms {
            out.push((col, coeff.checked_mul(weight)?));
        }

        Self::raw_exact(out, self.upper.checked_mul(weight)?)
    }

    /// Returns `self + weight * other` (`weight > 0`) preserving unnormalized integers for exact
    /// aggregation tracking.
    #[must_use]
    pub fn plus(&self, other: &Self, weight: i128) -> Option<Self> {
        if weight <= 0 {
            return None;
        }
        let mut out = self.terms.clone();
        for &(col, coeff) in &other.terms {
            out.push((col, coeff.checked_mul(weight)?));
        }
        let rhs = self.upper.checked_add(other.upper.checked_mul(weight)?)?;

        Self::raw_exact(out, rhs)
    }

    /// Eliminates tiny-magnitude coefficients whose ratio to the largest coefficient magnitude
    /// exceeds `max_dynamism` using valid column bounds, returning updated derivation and exact
    /// bound premises consumed.
    #[must_use]
    pub fn relax_tiny_terms(
        &self,
        col_sides: &[BoundSides],
        max_dynamism: u128,
    ) -> Option<(Self, Vec<(pf::ColumnPremise, i128)>)> {
        if max_dynamism == 0 || self.terms.len() <= 1 {
            return None;
        }
        let max_abs = self
            .terms
            .iter()
            .map(|&(_, c)| c.unsigned_abs())
            .max()
            .unwrap_or(0);
        let threshold = max_abs / max_dynamism;
        if threshold == 0 {
            return None;
        }

        let mut kept = Vec::with_capacity(self.terms.len());
        let mut new_upper = self.upper;
        let mut extra_premises = Vec::new();
        let mut changed = false;

        for &(col, coeff) in &self.terms {
            if coeff.unsigned_abs() < threshold
                && let Some(sides) = col_sides.get(col.slot())
            {
                if coeff > 0
                    && let Some(lo) = sides.exact_lower()
                {
                    new_upper = new_upper.checked_sub(coeff.checked_mul(i128::from(lo))?)?;
                    extra_premises
                        .push((pf::ColumnPremise::new(col, domain::Side::Lower, lo), coeff));
                    changed = true;
                    continue;
                }
                if coeff < 0
                    && let Some(hi) = sides.exact_upper()
                {
                    let abs_c = coeff.checked_neg()?;
                    new_upper = new_upper.checked_add(abs_c.checked_mul(i128::from(hi))?)?;
                    extra_premises
                        .push((pf::ColumnPremise::new(col, domain::Side::Upper, hi), abs_c));
                    changed = true;
                    continue;
                }
            }
            kept.push((col, coeff));
        }

        if !changed || kept.is_empty() {
            return None;
        }
        let deriv = Self::new(kept, new_upper)?;

        Some((deriv, extra_premises))
    }

    /// Reduces coefficients by their greatest common divisor, flooring `upper` only when all
    /// columns in `self` are integer; otherwise divides only when `upper` is an exact multiple.
    #[must_use]
    pub(crate) fn gcd_reduce(
        &self,
        problem: &problem::Problem,
    ) -> Option<(Self, i128, pf::RoundMode)> {
        if self.terms.is_empty() {
            return None;
        }
        let all_integer = self.all_integer(problem);
        let mut gcd_u128 = 0_u128;
        for &(_, v) in &self.terms {
            if gcd_u128 == 1 {
                break;
            }
            gcd_u128 = integer::gcd_u128(gcd_u128, v.unsigned_abs());
        }
        let divisor = i128::try_from(gcd_u128)
            .ok()
            .filter(|&d| d > 0)
            .unwrap_or(1);
        if divisor <= 1 {
            return Some((self.clone(), 1, pf::RoundMode::Exact));
        }

        if all_integer {
            let reduced: Vec<(column::Id, i128)> = self
                .terms
                .iter()
                .map(|&(col, coeff)| (col, coeff / divisor))
                .collect();
            let new_upper = self.upper.div_euclid(divisor);
            let mode = if self.upper.rem_euclid(divisor) != 0 {
                pf::RoundMode::IntegerRounded
            } else {
                pf::RoundMode::Exact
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
            let reduced: Vec<(column::Id, i128)> = self
                .terms
                .iter()
                .map(|&(col, coeff)| (col, coeff / divisor))
                .collect();

            return Some((
                Self {
                    terms: reduced,
                    upper: self.upper / divisor,
                },
                divisor,
                pf::RoundMode::Exact,
            ));
        }

        Some((self.clone(), 1, pf::RoundMode::Exact))
    }

    fn all_integer(&self, problem: &problem::Problem) -> bool {
        self.terms.iter().all(|&(col, _)| {
            problem
                .columns()
                .get(col)
                .is_some_and(|c| c.integrality() == column::Integrality::Integer)
        })
    }

    /// Converts this inequality into an exact solver [`cut::Cut`].
    #[must_use]
    pub fn into_cut(
        &self,
        slot: cut::SeparatorSlot,
        problem: &problem::Problem,
        col_sides: &[BoundSides],
        proof: pf::CutProof,
    ) -> Option<cut::Cut> {
        self.build_cut_with_fallback(
            slot,
            FallbackContext {
                problem,
                bound_sides: col_sides,
                lineage: None,
                certified: policy::CertifiedMode::Off,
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
        proof: pf::CutProof,
        mut fallback: impl FnMut(column::Id, domain::Side) -> Option<RemainderSub>,
    ) -> Option<cut::Cut> {
        let (reduced, gcd_div, gcd_mode) = self.gcd_reduce(ctx.problem)?;
        let all_reduced_int = reduced.all_integer(ctx.problem);
        let gcd_proof = update_proof_for_coarsening(
            &proof,
            gcd_div,
            gcd_mode == pf::RoundMode::IntegerRounded,
            all_reduced_int,
            &[],
            &[],
            ctx.certified,
        )?;
        let coeff_safe = 1_u128 << 40;
        let rhs_safe = u128::from(domain::BOUND_LIMIT.unsigned_abs());
        if let Some(cut) = reduced.try_build_cut(slot, gcd_proof.clone(), coeff_safe, rhs_safe) {
            return Some(cut);
        }

        // Exact power-of-two upward relaxation when coefficients exceed LP solver limits.
        reduced.build_cut_bounded_dynamism_with_fallback_inner(
            slot,
            ctx,
            gcd_proof,
            coeff_safe,
            &mut fallback,
        )
    }

    /// Converts into an exact [`cut::Cut`] while guaranteeing coefficient dynamism is at most
    /// `max_dynamism` using safe power-of-two upward relaxation over column bounds.
    #[must_use]
    pub fn into_cut_bounded_dynamism(
        &self,
        slot: cut::SeparatorSlot,
        problem: &problem::Problem,
        col_sides: &[BoundSides],
        proof: pf::CutProof,
        max_dynamism: u128,
    ) -> Option<cut::Cut> {
        self.build_cut_bounded_dynamism_with_fallback(
            slot,
            FallbackContext {
                problem,
                bound_sides: col_sides,
                lineage: None,
                certified: policy::CertifiedMode::Off,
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
        proof: pf::CutProof,
        max_dynamism: u128,
        mut fallback: impl FnMut(column::Id, domain::Side) -> Option<RemainderSub>,
    ) -> Option<cut::Cut> {
        if max_dynamism == 0 || self.terms.is_empty() {
            return None;
        }
        let (reduced, gcd_div, gcd_mode) = self.gcd_reduce(ctx.problem)?;
        let all_reduced_int = reduced.all_integer(ctx.problem);
        let gcd_proof = update_proof_for_coarsening(
            &proof,
            gcd_div,
            gcd_mode == pf::RoundMode::IntegerRounded,
            all_reduced_int,
            &[],
            &[],
            ctx.certified,
        )?;

        reduced.build_cut_bounded_dynamism_with_fallback_inner(
            slot,
            ctx,
            gcd_proof,
            max_dynamism,
            &mut fallback,
        )
    }

    fn try_build_cut(
        &self,
        slot: cut::SeparatorSlot,
        proof: pf::CutProof,
        coeff_safe: u128,
        rhs_safe: u128,
    ) -> Option<cut::Cut> {
        if self.terms.is_empty() {
            return None;
        }
        let max_term_abs = self
            .terms
            .iter()
            .map(|&(_, c)| c.unsigned_abs())
            .max()
            .unwrap_or(0);
        if max_term_abs > coeff_safe || self.upper.unsigned_abs() > rhs_safe {
            return None;
        }
        let terms: Vec<(column::Id, i64)> = self
            .terms
            .iter()
            .filter_map(|&(col, c)| i64::try_from(c).ok().map(|v| (col, v)))
            .collect();
        if terms.len() != self.terms.len() {
            return None;
        }
        let rhs = i64::try_from(self.upper).ok()?;

        cut::Cut::new(slot, terms, rhs, proof)
    }

    fn build_cut_bounded_dynamism_with_fallback_inner(
        &self,
        slot: cut::SeparatorSlot,
        ctx: FallbackContext<'_>,
        proof: pf::CutProof,
        max_dynamism: u128,
        fallback: &mut impl FnMut(column::Id, domain::Side) -> Option<RemainderSub>,
    ) -> Option<cut::Cut> {
        if max_dynamism == 0 || self.terms.is_empty() {
            return None;
        }
        let coeff_safe = 1_u128 << 40;
        let rhs_safe = u128::from(domain::BOUND_LIMIT.unsigned_abs());
        for shift in 0..=80_u32 {
            let div = 1_i128 << shift;
            let Some(sub_res) = self.substitute_unbounded_remainders(
                ctx.bound_sides,
                div,
                &proof,
                ctx.lineage,
                fallback,
            ) else {
                continue;
            };
            let mut scaled = Vec::with_capacity(sub_res.deriv.terms.len());
            let mut rhs = sub_res.deriv.upper;
            let mut extra_cols = sub_res.extra_cols;
            let mut failed = false;
            for &(col, c) in &sub_res.deriv.terms {
                let q_lo = c.div_euclid(div);
                let Some(prod_lo) = q_lo.checked_mul(div) else {
                    failed = true;
                    break;
                };
                let r_lo = c - prod_lo;
                if r_lo == 0 {
                    if q_lo != 0 {
                        scaled.push((col, q_lo));
                    }
                    continue;
                }
                let Some(sides) = ctx.bound_sides.get(col.slot()) else {
                    failed = true;
                    break;
                };
                let (q, rem, side, bound_val) = match (sides.exact_lower(), sides.exact_upper()) {
                    (Some(lo), Some(hi)) => {
                        let lo_cost = r_lo.abs().saturating_mul(i128::from(lo).abs());
                        let Some(r_hi) = r_lo.checked_sub(div) else {
                            failed = true;
                            break;
                        };
                        let hi_cost = r_hi.abs().saturating_mul(i128::from(hi).abs());
                        if lo_cost <= hi_cost {
                            (q_lo, r_lo, domain::Side::Lower, lo)
                        } else {
                            let Some(q_hi) = q_lo.checked_add(1) else {
                                failed = true;
                                break;
                            };
                            (q_hi, r_hi, domain::Side::Upper, hi)
                        }
                    }
                    (Some(lo), None) => (q_lo, r_lo, domain::Side::Lower, lo),
                    (None, Some(hi)) => {
                        let Some(r_hi) = r_lo.checked_sub(div) else {
                            failed = true;
                            break;
                        };
                        let Some(q_hi) = q_lo.checked_add(1) else {
                            failed = true;
                            break;
                        };
                        (q_hi, r_hi, domain::Side::Upper, hi)
                    }
                    (None, None) => {
                        failed = true;
                        break;
                    }
                };
                if rem > 0 {
                    let Some(delta) = rem.checked_mul(i128::from(bound_val)) else {
                        failed = true;
                        break;
                    };
                    let Some(next) = rhs.checked_sub(delta) else {
                        failed = true;
                        break;
                    };
                    rhs = next;
                    extra_cols.push((pf::ColumnPremise::new(col, side, bound_val), rem));
                } else {
                    let Some(abs_r) = rem.checked_neg() else {
                        failed = true;
                        break;
                    };
                    let Some(delta) = abs_r.checked_mul(i128::from(bound_val)) else {
                        failed = true;
                        break;
                    };
                    let Some(next) = rhs.checked_add(delta) else {
                        failed = true;
                        break;
                    };
                    rhs = next;
                    extra_cols.push((pf::ColumnPremise::new(col, side, bound_val), abs_r));
                }
                if q != 0 {
                    scaled.push((col, q));
                }
            }
            if failed || scaled.is_empty() {
                continue;
            }
            let rhs_rem = rhs.rem_euclid(div);
            let all_scaled_int = scaled.iter().all(|&(c, _)| {
                ctx.problem
                    .columns()
                    .get(c)
                    .is_some_and(|info| info.integrality() == column::Integrality::Integer)
            });
            let rhs_q = if all_scaled_int {
                rhs.div_euclid(div)
            } else {
                let Some(ceil_q) = rhs.div_euclid(div).checked_add(i128::from(rhs_rem != 0)) else {
                    continue;
                };
                ceil_q
            };
            let max_term_abs = scaled
                .iter()
                .map(|&(_, coeff)| coeff.unsigned_abs())
                .max()
                .unwrap_or(0);
            if max_term_abs > coeff_safe || rhs_q.unsigned_abs() > rhs_safe {
                continue;
            }
            let Some(cand) = Self::raw_exact(scaled, rhs_q) else {
                continue;
            };
            let terms_i64: Vec<(column::Id, i64)> = cand
                .terms
                .iter()
                .filter_map(|&(col, c)| i64::try_from(c).ok().map(|v| (col, v)))
                .collect();
            let Ok(rhs_i64) = i64::try_from(cand.upper) else {
                continue;
            };
            if terms_i64.len() != cand.terms.len() {
                continue;
            }
            let mut step_proof = proof.clone();
            if let Some(val) = sub_res.validity {
                step_proof.validity = val;
            }
            let Some(updated_proof) = update_proof_for_coarsening(
                &step_proof,
                div,
                rhs_rem != 0 && all_scaled_int,
                all_scaled_int,
                &sub_res.extra_rows,
                &extra_cols,
                ctx.certified,
            ) else {
                continue;
            };
            if let Some(cut) = cut::Cut::new(slot, terms_i64, rhs_i64, updated_proof)
                && cut.dynamism().is_some_and(|d| d <= max_dynamism)
            {
                return Some(cut);
            }
        }

        None
    }

    fn substitute_unbounded_remainders(
        &self,
        bound_sides: &[BoundSides],
        divisor: i128,
        proof: &pf::CutProof,
        lineage: Option<&space_node::Lineage>,
        fallback: &mut impl FnMut(column::Id, domain::Side) -> Option<RemainderSub>,
    ) -> Option<SubstitutedRemainders> {
        let needs_sub = divisor > 1
            && self.terms.iter().any(|&(col, coeff)| {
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
                validity: Some(proof.validity),
            });
        }

        let mut working_terms: BTreeMap<column::Id, i128> = self.terms.iter().copied().collect();
        let mut working_upper = self.upper;
        let mut extra_rows = Vec::new();
        let mut extra_cols = Vec::new();
        let mut joined_validity = proof.validity;

        for &(col, coeff) in &self.terms {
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
                    // Add `(-r_hi) * (col - factor * bin <= offset)` -> col moves to `(q_lo + 1) * divisor`.
                    let w = r_hi.checked_neg()?;
                    let tc = coeff.checked_add(w)?;
                    let bd = r_hi.checked_mul(sub.factor)?;
                    let ud = w.checked_mul(sub.offset)?;
                    (w, tc, bd, ud)
                }
                domain::Side::Lower => {
                    // Add `r_lo * (-col + factor * bin <= -offset)` -> col moves to `q_lo * divisor`.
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

        let raw: Vec<(column::Id, i128)> = working_terms.into_iter().collect();
        let deriv = Self::raw_exact(raw, working_upper)?;

        Some(SubstitutedRemainders {
            deriv,
            extra_rows,
            extra_cols,
            validity: Some(joined_validity),
        })
    }
}

fn update_proof_for_coarsening(
    proof: &pf::CutProof,
    div: i128,
    rounded_step: bool,
    all_scaled_int: bool,
    extra_rows: &[(pf::RowPremise, i128)],
    extra_cols: &[(pf::ColumnPremise, i128)],
    certified: policy::CertifiedMode,
) -> Option<pf::CutProof> {
    if div == 1 && extra_rows.is_empty() && extra_cols.is_empty() {
        return Some(proof.clone());
    }
    let is_vipr = matches!(certified, policy::CertifiedMode::Vipr);
    let mut updated = proof.clone();
    if let pf::ProofEvidence::Combined(ref mut comb) = updated.evidence
        && comb.divisor == 1
        && comb.round == pf::RoundMode::Exact
        && (all_scaled_int || div == 1)
    {
        comb.rows.extend(extra_rows.iter().copied());
        comb.columns.extend(extra_cols.iter().copied());
        comb.divisor = comb.divisor.checked_mul(div)?;
        if rounded_step {
            comb.round = pf::RoundMode::IntegerRounded;
        }
        return Some(updated);
    }
    if let pf::ProofEvidence::Split(ref mut split) = updated.evidence
        && extra_rows.is_empty()
        && extra_cols.is_empty()
        && !rounded_step
        && (all_scaled_int || div == 1)
    {
        for arm in &mut split.arms {
            arm.divisor = arm.divisor.checked_mul(div)?;
        }
        return Some(updated);
    }
    if is_vipr {
        return None;
    }
    let round = if rounded_step {
        pf::RoundMode::IntegerRounded
    } else {
        pf::RoundMode::Exact
    };
    updated.evidence = pf::ProofEvidence::Relaxed(Box::new(pf::RelaxedProof::new(
        Box::new(updated.evidence),
        div,
        extra_rows.to_vec(),
        extra_cols.to_vec(),
        round,
    )));

    Some(updated)
}

/// Exact integer MIR rounding multiplier state for divisor `delta > 0` and RHS `b`.
#[derive(Clone, Copy, Debug)]
pub struct MirRounding {
    divisor: i128,
    q0: i128,
    r0: i128,
    rem_comp: i128,
}

impl MirRounding {
    /// Initializes MIR rounding parameters for `(b, divisor)` returning `None` when `divisor <= 0`
    /// or `b` is already an exact multiple of `divisor`.
    #[must_use]
    pub fn new(upper: i128, divisor: i128) -> Option<Self> {
        if divisor <= 0 {
            return None;
        }
        let q0 = upper.div_euclid(divisor);
        let r0 = upper.rem_euclid(divisor);
        if r0 == 0 {
            return None;
        }
        let rem_comp = divisor.checked_sub(r0)?;
        (rem_comp > 0).then_some(Self {
            divisor,
            q0,
            r0,
            rem_comp,
        })
    }

    /// Returns exact MIR rounded RHS `(divisor - r0) * floor(b / divisor)`.
    #[must_use]
    pub fn rhs(&self) -> Option<i128> {
        self.rem_comp.checked_mul(self.q0)
    }

    /// Rounds an integer shifted variable coefficient `s_coeff * s_j` cleanly in exact arithmetic.
    #[must_use]
    pub fn integer_coeff(&self, s_coeff: i128) -> Option<i128> {
        let qj = s_coeff.div_euclid(self.divisor);
        let rj = s_coeff.rem_euclid(self.divisor);
        let base = self.rem_comp.checked_mul(qj)?;
        if rj > self.r0 {
            base.checked_add(rj.checked_sub(self.r0)?)
        } else {
            Some(base)
        }
    }

    /// Returns the exact scaled MIR coefficient for continuous slack `s >= 0`: `-(-s_coeff).max(0)`.
    /// Positive continuous slacks drop (`0`), negative ones carry `-abs(s_coeff)`.
    #[must_use]
    pub const fn continuous_coeff(&self, s_coeff: i128) -> i128 {
        if s_coeff < 0 { s_coeff } else { 0 }
    }
}

/// Checks whether a [`kernel_model::Model`] matches exact integer bounds at a candidate point.
#[must_use]
pub fn satisfiable_row_activity(row: &[kernel_model::CsrTerm], point: &[i128]) -> Option<i128> {
    let mut sum = 0_i128;
    for term in row {
        let val = *point.get(term.column.slot())?;
        sum = sum.checked_add(i128::from(term.coeff).checked_mul(val)?)?;
    }

    Some(sum)
}

/// Helper converting an LP solution row reference to its [`row_origin::RowRef`] slot when valid.
#[must_use]
pub const fn pool_row_ref(slot: u32) -> row_origin::RowRef {
    row_origin::RowRef::Pool(row_origin::PoolRef::new(slot))
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};

    use crate::cuts::exact;

    #[test]
    fn merge_ops_is_linear_plus_priced_comparisons_across_scales() {
        assert_eq!(exact::merge_ops(0), 2);
        assert_eq!(exact::merge_ops(1), 2);
        let mut prev = exact::merge_ops(1);
        for shift in 1_u32..=20 {
            let n = 1_usize << shift;
            let ops = exact::merge_ops(n);
            let n64 = u64::try_from(n).unwrap_or(u64::MAX);
            // The merge sweep is always paid; comparisons add a log-growing surcharge that stays
            // far below a whole operation per comparison.
            assert!(ops > n64, "n = {n}: {ops}");
            assert_eq!(ops, n64 + (n64 * u64::from(shift)).div_ceil(16), "n = {n}");
            assert!(ops < n64 * u64::from(shift).max(2), "n = {n}: {ops}");
            assert!(ops > prev, "monotone at n = {n}");
            prev = ops;
        }
    }

    #[test]
    fn mir_rounding_satisfies_exact_fractional_knapsack_cut() {
        // 2*x1 + 2*x2 <= 3 => MIR with divisor 2 yields x1 + x2 <= 1.
        let r = exact::MirRounding::new(3, 2).expect("non-integral RHS");
        assert_eq!(r.rhs(), Some(1));
        assert_eq!(r.integer_coeff(2), Some(1));
        assert_eq!(r.continuous_coeff(5), 0);
        assert_eq!(r.continuous_coeff(-5), -5);
    }

    #[test]
    fn bound_sides_read_problem_columns_and_rows_cleanly() {
        let mut mb = builder::Builder::new();
        let x = mb.add_binary().expect("x");
        let y = mb
            .add_column(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .expect("y"),
            )
            .expect("y col");
        let _c = mb
            .add_linear_domain(
                vec![(x, 2), (y, 1)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("row");
        let _ = mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1)],
            0,
            objective::HoldRule::exact(),
        );
        let prob = mb.build().expect("prob");

        let cols = exact::read_col_bound_sides(&prob);
        assert_eq!(cols.len(), 2);
        assert_eq!(cols.first().and_then(|s| s.exact_upper()), Some(1));
        assert_eq!(cols.get(1).and_then(|s| s.exact_lower()), Some(0));
        assert_eq!(cols.get(1).and_then(|s| s.exact_upper()), None);

        let rows = exact::read_row_bound_sides(&prob);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows.first().and_then(|s| s.exact_lower()), None);
        assert_eq!(rows.first().and_then(|s| s.exact_upper()), Some(5));
    }

    #[test]
    fn mixed_integer_derivation_and_coarsening_preserve_soundness_and_upper_bounds() {
        let mut mb = builder::Builder::new();
        let x_int = mb.add_integer(0, 10).expect("x_int");
        let y_cont = mb
            .add_column(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Finite(4),
                    column::Integrality::Continuous,
                )
                .expect("y_cont"),
            )
            .expect("y_cont col");
        let r0 = mb
            .add_linear_domain(
                vec![(x_int, 2), (y_cont, 2)],
                domain::Range::AtMost(3),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x_int, 1)],
            0,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = mb.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let proof = milp_model::kernel::cut_proof::CutProof::combined(
            prob.validity(),
            milp_model::kernel::cut_proof::CombinedProof::new(
                vec![(
                    milp_model::kernel::cut_proof::RowPremise::problem(
                        r0,
                        domain::Side::Upper,
                        1,
                        3,
                    ),
                    1,
                )],
                Vec::new(),
                2,
                milp_model::kernel::cut_proof::RoundMode::IntegerRounded,
            ),
        );

        // `2*x_int + 2*y_cont <= 3` must NOT be floored to `x_int + y_cont <= 1`!
        let mixed = exact::Derivation::new(vec![(x_int, 2), (y_cont, 2)], 3).expect("mixed");
        assert_eq!(mixed.upper(), 3);

        // Coarsening with a free-lower / finite-upper continuous variable (`y_cont <= 4`) and
        // dynamism cap 16 (`100_000_000 * x_int + 1 * y_cont <= 100_000_001`):
        // absorbs positive remainder on `y_cont` using `q = 0 + 1 = 1`, `rem = 1 - div < 0`,
        // `exact_upper() = 4`, and uses ceiling division for mixed-integer RHS!
        let big = exact::Derivation::new(vec![(x_int, 100_000_000), (y_cont, 1)], 100_000_001)
            .expect("big");
        let cut = big
            .into_cut_bounded_dynamism(
                milp_model::kernel::cut::SeparatorSlot::Mir,
                &prob,
                &col_sides,
                proof.clone(),
                16,
            )
            .expect("coarsened mixed cut");
        assert!(cut.dynamism().is_some_and(|d| d <= 16));
        assert!(matches!(
            cut.proof().evidence,
            milp_model::kernel::cut_proof::ProofEvidence::Relaxed(_)
        ));
        assert!(cut.satisfies_exact(&[1, 0]));
        assert!(cut.satisfies_exact(&[0, 4]));

        // Certified VIPR mode rejects un-certifiable relaxed cuts cleanly.
        let skipped = big.build_cut_bounded_dynamism_with_fallback(
            milp_model::kernel::cut::SeparatorSlot::Mir,
            exact::FallbackContext {
                problem: &prob,
                bound_sides: &col_sides,
                lineage: None,
                certified: milp_model::policy::CertifiedMode::Vipr,
            },
            proof,
            16,
            |_, _| None,
        );
        assert!(skipped.is_none());
    }
}
