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
use milp_core::{domain, row_origin};
use milp_exact::integer;

use crate::cuts::cut;
use crate::kernel::model as kernel_model;
use crate::lp_bridge::session;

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

    /// Records the exact [`cut::ColumnPremise`] witness justifying `s >= 0`.
    #[must_use]
    pub const fn premise(self, column: column::Id) -> cut::ColumnPremise {
        match self {
            Self::Lower(lo) => cut::ColumnPremise::new(column, domain::Side::Lower, lo),
            Self::Upper(hi) => cut::ColumnPremise::new(column, domain::Side::Upper, hi),
        }
    }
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
        let mut combined: BTreeMap<column::Id, i128> = BTreeMap::new();
        for (col, coeff) in raw_terms {
            if coeff != 0 {
                let entry = combined.entry(col).or_insert(0);
                *entry = entry.checked_add(coeff)?;
            }
        }
        let terms: Vec<(column::Id, i128)> =
            combined.into_iter().filter(|&(_, c)| c != 0).collect();
        if terms.is_empty() {
            return None;
        }

        let mut g = 0_u128;
        for &(_, c) in &terms {
            g = integer::gcd_u128(g, c.unsigned_abs());
        }
        let Ok(div) = i128::try_from(g) else {
            return Some(Self { terms, upper });
        };
        if div > 1 {
            let scaled_terms = terms.into_iter().map(|(c, v)| (c, v / div)).collect();
            let scaled_upper = upper.div_euclid(div);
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
        let mut combined: BTreeMap<column::Id, i128> = BTreeMap::new();
        for (col, coeff) in raw_terms {
            if coeff != 0 {
                let entry = combined.entry(col).or_insert(0);
                *entry = entry.checked_add(coeff)?;
            }
        }
        let terms: Vec<(column::Id, i128)> =
            combined.into_iter().filter(|&(_, c)| c != 0).collect();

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
    ) -> Option<(Self, Vec<(cut::ColumnPremise, i128)>)> {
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
                        .push((cut::ColumnPremise::new(col, domain::Side::Lower, lo), coeff));
                    changed = true;
                    continue;
                }
                if coeff < 0
                    && let Some(hi) = sides.exact_upper()
                {
                    let abs_c = coeff.checked_neg()?;
                    new_upper = new_upper.checked_add(abs_c.checked_mul(i128::from(hi))?)?;
                    extra_premises
                        .push((cut::ColumnPremise::new(col, domain::Side::Upper, hi), abs_c));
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

    /// Converts this inequality into an exact solver [`cut::Cut`].
    #[must_use]
    pub fn into_cut(
        &self,
        slot: cut::SeparatorSlot,
        problem: &problem::Problem,
        col_sides: &[BoundSides],
        proof: cut::CutProof,
    ) -> Option<cut::Cut> {
        if self.terms.is_empty() {
            return None;
        }
        let coeff_safe = 1_u128 << 40;
        let rhs_safe = u128::from(domain::BOUND_LIMIT.unsigned_abs());
        let max_term_abs = self
            .terms
            .iter()
            .map(|&(_, c)| c.unsigned_abs())
            .max()
            .unwrap_or(0);
        if max_term_abs <= coeff_safe && self.upper.unsigned_abs() <= rhs_safe {
            let terms: Vec<(column::Id, i64)> = self
                .terms
                .iter()
                .filter_map(|&(col, c)| i64::try_from(c).ok().map(|v| (col, v)))
                .collect();
            if terms.len() != self.terms.len() {
                return None;
            }
            let rhs = i64::try_from(self.upper).ok()?;
            return cut::Cut::new(slot, terms, rhs, proof);
        }

        // Exact power-of-two upward relaxation when coefficients exceed LP solver limits.
        self.into_cut_bounded_dynamism(slot, problem, col_sides, proof, coeff_safe)
    }

    /// Converts into an exact [`cut::Cut`] while guaranteeing coefficient dynamism is at most
    /// `max_dynamism` using safe power-of-two upward relaxation over column bounds.
    #[must_use]
    pub fn into_cut_bounded_dynamism(
        &self,
        slot: cut::SeparatorSlot,
        problem: &problem::Problem,
        col_sides: &[BoundSides],
        proof: cut::CutProof,
        max_dynamism: u128,
    ) -> Option<cut::Cut> {
        if max_dynamism == 0 || self.terms.is_empty() {
            return None;
        }
        let coeff_safe = 1_u128 << 40;
        let rhs_safe = u128::from(domain::BOUND_LIMIT.unsigned_abs());
        for shift in 0..=80_u32 {
            let div = 1_i128 << shift;
            let mut scaled = Vec::with_capacity(self.terms.len());
            let mut rhs = self.upper;
            let mut extra_cols = Vec::new();
            let mut failed = false;
            for &(col, c) in &self.terms {
                let q = c.div_euclid(div);
                let rem = c - q.saturating_mul(div);
                if rem != 0 {
                    let Some(sides) = col_sides.get(col.slot()) else {
                        failed = true;
                        break;
                    };
                    if rem > 0 {
                        let Some(lo) = sides.exact_lower() else {
                            failed = true;
                            break;
                        };
                        let Some(delta) = rem.checked_mul(i128::from(lo)) else {
                            failed = true;
                            break;
                        };
                        let Some(next) = rhs.checked_sub(delta) else {
                            failed = true;
                            break;
                        };
                        rhs = next;
                        extra_cols
                            .push((cut::ColumnPremise::new(col, domain::Side::Lower, lo), rem));
                    } else {
                        let Some(hi) = sides.exact_upper() else {
                            failed = true;
                            break;
                        };
                        let Some(abs_r) = rem.checked_neg() else {
                            failed = true;
                            break;
                        };
                        let Some(delta) = abs_r.checked_mul(i128::from(hi)) else {
                            failed = true;
                            break;
                        };
                        let Some(next) = rhs.checked_add(delta) else {
                            failed = true;
                            break;
                        };
                        rhs = next;
                        extra_cols
                            .push((cut::ColumnPremise::new(col, domain::Side::Upper, hi), abs_r));
                    }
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
                problem
                    .columns()
                    .get(c)
                    .is_some_and(|info| info.integrality() == column::Integrality::Integer)
            });
            if rhs_rem != 0 && !all_scaled_int {
                continue;
            }
            let rhs_q = rhs.div_euclid(div);
            let max_term_abs = scaled
                .iter()
                .map(|&(_, coeff)| coeff.unsigned_abs())
                .max()
                .unwrap_or(0);
            if max_term_abs > coeff_safe || rhs_q.unsigned_abs() > rhs_safe {
                continue;
            }
            let Some(cand) = Self::new(scaled, rhs_q) else {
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
            let Some(updated_proof) =
                update_proof_for_coarsening(&proof, div, rhs_rem != 0, all_scaled_int, &extra_cols)
            else {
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
}

fn update_proof_for_coarsening(
    proof: &cut::CutProof,
    div: i128,
    rounded_step: bool,
    all_scaled_int: bool,
    extra_cols: &[(cut::ColumnPremise, i128)],
) -> Option<cut::CutProof> {
    if div == 1 && extra_cols.is_empty() {
        return Some(proof.clone());
    }
    let mut updated = proof.clone();
    match &mut updated.evidence {
        cut::ProofEvidence::Combined(comb) => {
            if !extra_cols.is_empty()
                && (comb.divisor != 1 || comb.round == cut::RoundMode::IntegerRounded)
            {
                return None;
            }
            if !all_scaled_int && comb.round == cut::RoundMode::IntegerRounded {
                return None;
            }
            comb.divisor = comb.divisor.checked_mul(div)?;
            comb.columns.extend(extra_cols.iter().copied());
            if rounded_step {
                comb.round = cut::RoundMode::IntegerRounded;
            }
        }
        cut::ProofEvidence::Split(split) => {
            if !extra_cols.is_empty() || rounded_step {
                return None;
            }
            for arm in &mut split.arms {
                arm.divisor = arm.divisor.checked_mul(div)?;
            }
        }
    }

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
}
