//! Exact rational Farkas infeasibility certificates and linear dual bound verification.
//!
//! # References
//!
//! - Vasek Chvatal (1983). Linear Programming. W. H. Freeman.

use std::collections::BTreeMap;

use thiserror::Error;

use milp_exact::number;

use crate::problem::{self, column, constraint, objective, value};
use crate::space::validity;

/// Exact rational Farkas infeasibility certificate for a canonical [`problem::Problem`] linear
/// relaxation (including held level upper caps when scoped to a later level).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasCertificate {
    multipliers: Vec<(constraint::Id, number::Rational)>,
    held_caps: Vec<(constraint::Id, i128)>,
    validity: validity::Validity,
}

impl FarkasCertificate {
    /// Creates a Farkas certificate with constraint dual `multipliers`, active `held_caps`, and
    /// scope `validity`.
    pub fn new(
        multipliers: Vec<(constraint::Id, number::Rational)>,
        held_caps: Vec<(constraint::Id, i128)>,
        validity: validity::Validity,
    ) -> FarkasCertificate {
        FarkasCertificate {
            multipliers,
            held_caps,
            validity,
        }
    }

    /// Returns the dual row multipliers `(constraint::Id, y_i)`.
    pub fn multipliers(&self) -> &[(constraint::Id, number::Rational)] {
        &self.multipliers
    }

    /// Returns held constraint upper caps active when proving infeasibility.
    pub fn held_caps(&self) -> &[(constraint::Id, i128)] {
        &self.held_caps
    }

    /// Returns the validity scope under which this infeasibility proof holds.
    pub fn validity(&self) -> validity::Validity {
        self.validity
    }

    /// Verifies in exact rational arithmetic that `sum y_i (a_i^T x) <= upper` contradicts the
    /// column box minimum `lower <= sum_j (sum_i y_i a_{i,j}) x_j` (strict contradiction
    /// `lower > upper`).
    ///
    /// Constraints used must be sorted strictly by [`constraint::Id`] with non-zero multipliers.
    /// `Indicator` constraints are allowed only when their literal is fixed to `active_on` under
    /// `If` or `Iff` mode; `Cardinality` constraints expand to unit-sum rows over their binary
    /// columns.
    pub fn verify(&self, problem: &problem::Problem) -> Result<(), FarkasError> {
        let cap_map = collect_cap_map(problem, &self.held_caps, self.validity.reach(), None)?;
        let (reduced, row_upper) = combine_upper_rows(problem, &self.multipliers, &cap_map)?;
        let col_lower = column_lower_over_expr(problem, &reduced)?;

        if col_lower <= row_upper {
            return Err(FarkasError::NoContradiction {
                lower: col_lower,
                upper: row_upper,
            });
        }

        Ok(())
    }
}

/// Exact rational LP dual bound certificate proving `objective >= bound` at a lexicographic level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DualBoundCertificate {
    level: objective::LevelId,
    bound: number::Rational,
    multipliers: Vec<(constraint::Id, number::Rational)>,
    held_caps: Vec<(constraint::Id, i128)>,
    validity: validity::Validity,
}

impl DualBoundCertificate {
    /// Creates a dual bound certificate claiming `objective(level) >= bound`.
    pub fn new(
        level: objective::LevelId,
        bound: number::Rational,
        multipliers: Vec<(constraint::Id, number::Rational)>,
        held_caps: Vec<(constraint::Id, i128)>,
        validity: validity::Validity,
    ) -> DualBoundCertificate {
        DualBoundCertificate {
            level,
            bound,
            multipliers,
            held_caps,
            validity,
        }
    }

    /// Returns the lexicographic level bounded by this certificate.
    pub fn level(&self) -> objective::LevelId {
        self.level
    }

    /// Returns the claimed exact rational lower bound.
    pub fn bound(&self) -> &number::Rational {
        &self.bound
    }

    /// Returns the claimed bound rounded up to an exact [`value::Value`] if representable in `i128`
    /// fractions, if whole-grid/rational conversion applies.
    pub fn bound_ratio(&self) -> Option<value::Value> {
        let (numer, denom) = self.bound.as_ratio_i128()?;
        value::Value::ratio(numer, denom)
    }

    /// Returns the dual row multipliers.
    pub fn multipliers(&self) -> &[(constraint::Id, number::Rational)] {
        &self.multipliers
    }

    /// Returns held constraint upper caps active under this dual proof.
    pub fn held_caps(&self) -> &[(constraint::Id, i128)] {
        &self.held_caps
    }

    /// Returns the validity scope under which this dual bound holds.
    pub fn validity(&self) -> validity::Validity {
        self.validity
    }

    /// Verifies in exact rational arithmetic that the dual multipliers produce a valid lower
    /// bound `implied >= self.bound` on `problem` at `self.level`.
    pub fn verify(&self, problem: &problem::Problem) -> Result<number::Rational, FarkasError> {
        let Some(lvl) = problem.objectives().level(self.level) else {
            return Err(FarkasError::UnknownLevel(self.level));
        };
        let Some(obj) = problem.objectives().objective(lvl.objective()) else {
            return Err(FarkasError::UnknownLevel(self.level));
        };
        let cap_map = collect_cap_map(
            problem,
            &self.held_caps,
            self.validity.reach(),
            Some(self.level),
        )?;
        if !self.validity.reach().holds_at(self.level) {
            return Err(FarkasError::InvalidScope(self.level));
        }
        let (row_sum, row_lower) = combine_lower_rows(problem, &self.multipliers, &cap_map)?;

        let mut residual: BTreeMap<column::Id, number::Rational> = BTreeMap::new();
        for &(col, coeff) in obj.terms() {
            if coeff != 0 {
                let entry = residual.entry(col).or_insert_with(number::Rational::zero);
                *entry += number::Rational::from(coeff);
            }
        }
        for (col, y_a) in row_sum {
            let entry = residual.entry(col).or_insert_with(number::Rational::zero);
            *entry -= y_a;
        }
        residual.retain(|_, coeff| !coeff.is_zero());

        let box_lower = column_lower_over_expr(problem, &residual)?;
        let implied = row_lower + box_lower + number::Rational::from(lvl.offset());

        if implied < self.bound {
            return Err(FarkasError::BoundBelowClaim {
                implied,
                claimed: self.bound.clone(),
            });
        }

        Ok(implied)
    }
}

/// Errors returned when validating a [`FarkasCertificate`] or [`DualBoundCertificate`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum FarkasError {
    /// Multipliers or held caps were out of ascending id order or contained duplicates.
    #[error("certificate entries must be strictly ascending by constraint id")]
    Order,
    /// A constraint multiplier was zero (must be omitted for canonical sparse duals).
    #[error("zero multiplier on constraint {0:?}")]
    ZeroMultiplier(constraint::Id),
    /// Referenced constraint does not exist in the problem.
    #[error("unknown constraint {0:?}")]
    UnknownConstraint(constraint::Id),
    /// Referenced column does not exist in the problem.
    #[error("unknown column {0:?}")]
    UnknownColumn(column::Id),
    /// Referenced lexicographic level does not exist in the problem.
    #[error("unknown lexicographic level {0:?}")]
    UnknownLevel(objective::LevelId),
    /// Certificate validity reach does not hold at the bounded lexicographic level.
    #[error("certificate validity reach does not hold at level {0:?}")]
    InvalidScope(objective::LevelId),
    /// Held cap referenced a non-level constraint or exceeded certificate validity reach/level.
    #[error("held cap on constraint {0:?} is not valid for this certificate scope")]
    InvalidHeldCap(constraint::Id),
    /// Multiplier sign required a finite constraint side, but that side was infinite.
    #[error("constraint {0:?} lacks required finite side for multiplier sign")]
    InfiniteConstraintSide(constraint::Id),
    /// Non-zero reduced cost or aggregate coefficient required a finite column bound.
    #[error("column {0:?} lacks required finite bound")]
    InfiniteColumnBound(column::Id),
    /// An indicator constraint whose literal is not fixed active cannot serve as an unconditional
    /// linear Farkas row.
    #[error("indicator constraint {0:?} is not fixed active")]
    InactiveIndicator(constraint::Id),
    /// Farkas aggregate lower bound did not strictly exceed upper bound.
    #[error("Farkas check did not contradict: box minimum {lower} <= row maximum {upper}")]
    NoContradiction {
        /// Implied box lower bound.
        lower: number::Rational,
        /// Implied constraint upper bound.
        upper: number::Rational,
    },
    /// Dual multipliers yielded an exact lower bound strictly smaller than claimed.
    #[error("implied dual bound {implied} is below claimed bound {claimed}")]
    BoundBelowClaim {
        /// Verified exact lower bound from dual multipliers.
        implied: number::Rational,
        /// Claimed bound on the certificate.
        claimed: number::Rational,
    },
}

fn collect_cap_map(
    problem: &problem::Problem,
    held_caps: &[(constraint::Id, i128)],
    reach: validity::Reach,
    bounded_level: Option<objective::LevelId>,
) -> Result<BTreeMap<constraint::Id, i128>, FarkasError> {
    let mut map = BTreeMap::new();
    let mut prev: Option<constraint::Id> = None;
    for &(cid, cap) in held_caps {
        if let Some(last) = prev
            && cid <= last
        {
            return Err(FarkasError::Order);
        }
        prev = Some(cid);

        let Some(item) = problem.constraints().get(cid) else {
            return Err(FarkasError::UnknownConstraint(cid));
        };
        let constraint::Origin::Level(earlier) = item.origin() else {
            return Err(FarkasError::InvalidHeldCap(cid));
        };
        let Some(level_def) = problem.objectives().level(earlier) else {
            return Err(FarkasError::InvalidHeldCap(cid));
        };
        if let Some(level_row) = level_def.row()
            && level_row != cid
        {
            return Err(FarkasError::InvalidHeldCap(cid));
        }
        if !validity::Reach::After(earlier).covers(reach) {
            return Err(FarkasError::InvalidHeldCap(cid));
        }
        if let Some(level) = bounded_level
            && earlier >= level
        {
            return Err(FarkasError::InvalidHeldCap(cid));
        }

        map.insert(cid, cap);
    }

    Ok(map)
}

fn combine_upper_rows(
    problem: &problem::Problem,
    multipliers: &[(constraint::Id, number::Rational)],
    held_caps: &BTreeMap<constraint::Id, i128>,
) -> Result<(BTreeMap<column::Id, number::Rational>, number::Rational), FarkasError> {
    let mut combined: BTreeMap<column::Id, number::Rational> = BTreeMap::new();
    let mut rhs = number::Rational::zero();
    let mut prev: Option<constraint::Id> = None;

    for (cid, y) in multipliers {
        if let Some(last) = prev
            && *cid <= last
        {
            return Err(FarkasError::Order);
        }
        prev = Some(*cid);
        if y.is_zero() {
            return Err(FarkasError::ZeroMultiplier(*cid));
        }

        let (lo, mut hi, terms) = constraint_linear_spec(problem, *cid)?;
        if let Some(&cap) = held_caps.get(cid) {
            let cap_rat = number::Rational::from(cap);
            hi = Some(match hi {
                Some(existing) if existing < cap_rat => existing,
                _ => cap_rat,
            });
        }

        let side = if y.is_positive() { hi } else { lo };
        let Some(bound) = side else {
            return Err(FarkasError::InfiniteConstraintSide(*cid));
        };
        rhs += y * &bound;

        for (col, coeff) in terms {
            if coeff != 0 {
                let entry = combined.entry(col).or_insert_with(number::Rational::zero);
                *entry += y * &number::Rational::from(coeff);
            }
        }
    }
    combined.retain(|_, coeff| !coeff.is_zero());

    Ok((combined, rhs))
}

fn combine_lower_rows(
    problem: &problem::Problem,
    multipliers: &[(constraint::Id, number::Rational)],
    held_caps: &BTreeMap<constraint::Id, i128>,
) -> Result<(BTreeMap<column::Id, number::Rational>, number::Rational), FarkasError> {
    let mut combined: BTreeMap<column::Id, number::Rational> = BTreeMap::new();
    let mut rhs = number::Rational::zero();
    let mut prev: Option<constraint::Id> = None;

    for (cid, y) in multipliers {
        if let Some(last) = prev
            && *cid <= last
        {
            return Err(FarkasError::Order);
        }
        prev = Some(*cid);
        if y.is_zero() {
            return Err(FarkasError::ZeroMultiplier(*cid));
        }

        let (lo, mut hi, terms) = constraint_linear_spec(problem, *cid)?;
        if let Some(&cap) = held_caps.get(cid) {
            let cap_rat = number::Rational::from(cap);
            hi = Some(match hi {
                Some(existing) if existing < cap_rat => existing,
                _ => cap_rat,
            });
        }

        let side = if y.is_positive() { lo } else { hi };
        let Some(bound) = side else {
            return Err(FarkasError::InfiniteConstraintSide(*cid));
        };
        rhs += y * &bound;

        for (col, coeff) in terms {
            if coeff != 0 {
                let entry = combined.entry(col).or_insert_with(number::Rational::zero);
                *entry += y * &number::Rational::from(coeff);
            }
        }
    }
    combined.retain(|_, coeff| !coeff.is_zero());

    Ok((combined, rhs))
}

fn column_lower_over_expr(
    problem: &problem::Problem,
    expr: &BTreeMap<column::Id, number::Rational>,
) -> Result<number::Rational, FarkasError> {
    let mut lower = number::Rational::zero();
    for (&col_id, coeff) in expr {
        if coeff.is_zero() {
            continue;
        }
        let Some(col) = problem.columns().get(col_id) else {
            return Err(FarkasError::UnknownColumn(col_id));
        };
        let bound = if coeff.is_positive() {
            match col.lower() {
                column::Side::Finite(lo) => number::Rational::from(lo),
                column::Side::Free => return Err(FarkasError::InfiniteColumnBound(col_id)),
            }
        } else {
            match col.upper() {
                column::Side::Finite(hi) => number::Rational::from(hi),
                column::Side::Free => return Err(FarkasError::InfiniteColumnBound(col_id)),
            }
        };
        lower += coeff * &bound;
    }

    Ok(lower)
}

type LinearRowSpec = (
    Option<number::Rational>,
    Option<number::Rational>,
    Vec<(column::Id, i64)>,
);

fn constraint_linear_spec(
    problem: &problem::Problem,
    cid: constraint::Id,
) -> Result<LinearRowSpec, FarkasError> {
    let Some(item) = problem.constraints().get(cid) else {
        return Err(FarkasError::UnknownConstraint(cid));
    };
    match item.kind() {
        constraint::ConstraintKind::Linear(lin) => {
            let (lo, hi) = lin.bounds();
            Ok((
                lo.map(number::Rational::from),
                hi.map(number::Rational::from),
                lin.terms().to_vec(),
            ))
        }
        constraint::ConstraintKind::Indicator(ind) => {
            let Some(lit) = problem.columns().get(ind.literal()) else {
                return Err(FarkasError::UnknownColumn(ind.literal()));
            };
            let target = ind.active_on().value();
            let active_fixed = lit.lower() == column::Side::Finite(target)
                && lit.upper() == column::Side::Finite(target);
            if !active_fixed
                || !matches!(
                    ind.mode(),
                    constraint::IndicatorMode::If | constraint::IndicatorMode::Iff
                )
            {
                return Err(FarkasError::InactiveIndicator(cid));
            }
            let (lo, hi) = ind.bounds();
            Ok((
                lo.map(number::Rational::from),
                hi.map(number::Rational::from),
                ind.terms().to_vec(),
            ))
        }
        constraint::ConstraintKind::Cardinality(card) => {
            let (lo, hi) = card.range().bounds();
            let terms = card.columns().iter().map(|&c| (c, 1_i64)).collect();
            Ok((
                lo.map(number::Rational::from),
                hi.map(number::Rational::from),
                terms,
            ))
        }
    }
}
