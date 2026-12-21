//! Ergonomic exact linear expression and constraint operator DSL.
//!
//! Supports scalar-variable multiplication (`2 * x`, `x * 2`, `Rational * x`, `Decimal * x`,
//! `0.5 * x`), linear addition and subtraction (`2 * x + y`, `-x`, `expr + 5`), slice/iterator
//! sums (`[(x, 2), (y, 1)]`, `vars.iter().copied()`), exact linear comparisons via `.le`/`.ge`/`.eq`/`.between`,
//! native [`Trigger`] implications (`z.is_zero().implies(x.le(0))`, [`IndicatorConstraint`]),
//! native binary cardinality constraints ([`CardinalityConstraint`]), and the [`crate::constraint!`] macro.

use std::collections::BTreeMap;

mod constraints;
mod ops;

pub use self::constraints::{
    CardinalityConstraint, IndicatorConstraint, IntoConstraint, LinearConstraint, Trigger, eq, ge,
    le, range, sum,
};
use crate::model::bounds;
use crate::{exact, model};

/// Sealed scalar coefficient conversion (`i64`, `f64`, [`exact::Rational`], [`exact::Decimal`]).
pub trait IntoCoeff: sealed_coeff::Sealed {}

pub(crate) fn insert_term<V: Ord>(
    terms: &mut BTreeMap<V, exact::Rational>,
    var: V,
    coeff: exact::Rational,
) {
    if coeff.is_zero() {
        return;
    }
    let next = match terms.remove(&var) {
        Some(prev) => prev + coeff,
        None => coeff,
    };
    if !next.is_zero() {
        terms.insert(var, next);
    }
}

pub(crate) fn coerce_coeff<C: IntoCoeff>(coeff: C) -> Result<exact::Rational, model::BuildError> {
    coeff.into_rational_coeff()
}

mod sealed_coeff {
    use crate::{exact, model};

    pub trait Sealed {
        fn into_rational_coeff(self) -> Result<exact::Rational, model::BuildError>;
    }

    impl Sealed for i64 {
        fn into_rational_coeff(self) -> Result<exact::Rational, model::BuildError> {
            Ok(exact::Rational::from_i64(self))
        }
    }

    impl Sealed for f64 {
        fn into_rational_coeff(self) -> Result<exact::Rational, model::BuildError> {
            exact::Rational::from_f64_literal(self).map_err(|_| model::BuildError::NonFiniteFloat)
        }
    }

    impl Sealed for exact::Rational {
        fn into_rational_coeff(self) -> Result<exact::Rational, model::BuildError> {
            Ok(self)
        }
    }

    impl Sealed for &exact::Rational {
        fn into_rational_coeff(self) -> Result<exact::Rational, model::BuildError> {
            Ok(self.clone())
        }
    }

    impl Sealed for exact::Decimal {
        fn into_rational_coeff(self) -> Result<exact::Rational, model::BuildError> {
            Ok(self.to_rational())
        }
    }

    impl Sealed for &exact::Decimal {
        fn into_rational_coeff(self) -> Result<exact::Rational, model::BuildError> {
            Ok(self.to_rational())
        }
    }
}

impl IntoCoeff for i64 {}
impl IntoCoeff for f64 {}
impl IntoCoeff for exact::Rational {}
impl IntoCoeff for &exact::Rational {}
impl IntoCoeff for exact::Decimal {}
impl IntoCoeff for &exact::Decimal {}

/// Sealed item type accepted inside slices and iterators convertible into [`LinearExpr`].
pub trait ExprTerm: sealed_term::Sealed {}

mod sealed_term {
    use crate::{exact, model};

    pub trait Sealed {
        fn push_into(self, expr: &mut super::LinearExpr);
    }

    impl Sealed for model::Var {
        fn push_into(self, expr: &mut super::LinearExpr) {
            expr.add_term(self, exact::Rational::ONE);
        }
    }

    impl Sealed for &model::Var {
        fn push_into(self, expr: &mut super::LinearExpr) {
            expr.add_term(*self, exact::Rational::ONE);
        }
    }

    impl<C: super::IntoCoeff> Sealed for (model::Var, C) {
        fn push_into(self, expr: &mut super::LinearExpr) {
            match super::sealed_coeff::Sealed::into_rational_coeff(self.1) {
                Ok(c) => expr.add_term(self.0, c),
                Err(e) => expr.record_error(e),
            }
        }
    }

    impl<C> Sealed for &(model::Var, C)
    where
        C: Clone + super::IntoCoeff,
    {
        fn push_into(self, expr: &mut super::LinearExpr) {
            match super::sealed_coeff::Sealed::into_rational_coeff(self.1.clone()) {
                Ok(c) => expr.add_term(self.0, c),
                Err(e) => expr.record_error(e),
            }
        }
    }
}

impl ExprTerm for model::Var {}
impl ExprTerm for &model::Var {}
impl<C: IntoCoeff> ExprTerm for (model::Var, C) {}
impl<C: Clone + IntoCoeff> ExprTerm for &(model::Var, C) {}

/// Types convertible into an exact affine [`LinearExpr`].
///
/// Implemented for [`LinearExpr`], `&LinearExpr`, [`model::Var`], and any slice, array, vector,
/// or iterator yielding [`model::Var`] or `(model::Var, coeff)` items.
pub trait IntoLinearExpr: sealed_expr::Sealed {}

mod sealed_expr {
    use crate::model;

    pub trait Sealed {
        fn into_linear_expr(self) -> super::LinearExpr;
    }

    impl Sealed for super::LinearExpr {
        fn into_linear_expr(self) -> super::LinearExpr {
            self
        }
    }

    impl Sealed for &super::LinearExpr {
        fn into_linear_expr(self) -> super::LinearExpr {
            self.clone()
        }
    }

    impl Sealed for model::Var {
        fn into_linear_expr(self) -> super::LinearExpr {
            super::LinearExpr::from(self)
        }
    }

    impl<I, T> Sealed for I
    where
        I: IntoIterator<Item = T>,
        T: super::ExprTerm,
    {
        fn into_linear_expr(self) -> super::LinearExpr {
            let mut expr = super::LinearExpr::zero();
            for item in self {
                item.push_into(&mut expr);
            }
            expr
        }
    }
}

impl IntoLinearExpr for LinearExpr {}
impl IntoLinearExpr for &LinearExpr {}
impl IntoLinearExpr for model::Var {}
impl<I, T> IntoLinearExpr for I
where
    I: IntoIterator<Item = T>,
    T: ExprTerm,
{
}

/// Sealed right-hand side accepted by `.le(rhs)`, `.ge(rhs)`, and `.eq(rhs)` on [`model::Var`]
/// and [`LinearExpr`].
pub trait IntoRhs: sealed_rhs::Sealed {}

mod sealed_rhs {
    use crate::{exact, model};

    pub trait Sealed {
        fn into_rhs_expr(self) -> super::LinearExpr;
    }

    impl Sealed for i64 {
        fn into_rhs_expr(self) -> super::LinearExpr {
            super::LinearExpr::constant(exact::Rational::from_i64(self))
        }
    }

    impl Sealed for f64 {
        fn into_rhs_expr(self) -> super::LinearExpr {
            match exact::Rational::from_f64_literal(self) {
                Ok(c) => super::LinearExpr::constant(c),
                Err(_) => super::LinearExpr::from_error(model::BuildError::NonFiniteFloat),
            }
        }
    }

    impl Sealed for exact::Rational {
        fn into_rhs_expr(self) -> super::LinearExpr {
            super::LinearExpr::constant(self)
        }
    }

    impl Sealed for &exact::Rational {
        fn into_rhs_expr(self) -> super::LinearExpr {
            super::LinearExpr::constant(self.clone())
        }
    }

    impl Sealed for exact::Decimal {
        fn into_rhs_expr(self) -> super::LinearExpr {
            super::LinearExpr::constant(self.to_rational())
        }
    }

    impl Sealed for &exact::Decimal {
        fn into_rhs_expr(self) -> super::LinearExpr {
            super::LinearExpr::constant(self.to_rational())
        }
    }

    impl Sealed for model::Var {
        fn into_rhs_expr(self) -> super::LinearExpr {
            super::LinearExpr::from(self)
        }
    }

    impl Sealed for &model::Var {
        fn into_rhs_expr(self) -> super::LinearExpr {
            super::LinearExpr::from(*self)
        }
    }

    impl Sealed for super::LinearExpr {
        fn into_rhs_expr(self) -> super::LinearExpr {
            self
        }
    }

    impl Sealed for &super::LinearExpr {
        fn into_rhs_expr(self) -> super::LinearExpr {
            self.clone()
        }
    }
}

impl IntoRhs for i64 {}
impl IntoRhs for f64 {}
impl IntoRhs for exact::Rational {}
impl IntoRhs for &exact::Rational {}
impl IntoRhs for exact::Decimal {}
impl IntoRhs for &exact::Decimal {}
impl IntoRhs for model::Var {}
impl IntoRhs for &model::Var {}
impl IntoRhs for LinearExpr {}
impl IntoRhs for &LinearExpr {}

/// Exact affine linear expression `Σ c_i * x_i + constant`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LinearExpr {
    terms: BTreeMap<model::Var, exact::Rational>,
    constant: exact::Rational,
    error: Option<model::BuildError>,
}

impl LinearExpr {
    /// Additive identity `0`.
    #[must_use]
    pub fn zero() -> Self {
        Self::default()
    }

    /// Constant affine expression `c`.
    #[must_use]
    pub fn constant(value: exact::Rational) -> Self {
        Self {
            terms: BTreeMap::new(),
            constant: value,
            error: None,
        }
    }

    /// Single scaled variable term `coeff * var`.
    #[must_use]
    pub fn term(var: model::Var, coeff: exact::Rational) -> Self {
        let mut expr = Self::zero();
        expr.add_term(var, coeff);
        expr
    }

    /// Builds an affine expression from any [`IntoLinearExpr`] (slices, iterators, variables, or
    /// existing expressions).
    #[must_use]
    pub fn sum(input: impl IntoLinearExpr) -> Self {
        input.into_linear_expr()
    }

    /// Creates a `<= rhs` linear constraint (`self <= rhs`).
    #[must_use]
    pub fn le(self, rhs: impl IntoRhs) -> LinearConstraint {
        self.into_comparison(None, Some(rhs.into_rhs_expr()))
    }

    /// Creates a `>= rhs` linear constraint (`self >= rhs`).
    #[must_use]
    pub fn ge(self, rhs: impl IntoRhs) -> LinearConstraint {
        self.into_comparison(Some(rhs.into_rhs_expr()), None)
    }

    /// Creates an equality `== rhs` linear constraint (`self == rhs`).
    #[must_use]
    pub fn eq(self, rhs: impl IntoRhs) -> LinearConstraint {
        let rhs_expr = rhs.into_rhs_expr();
        self.into_comparison(Some(rhs_expr.clone()), Some(rhs_expr))
    }

    /// Creates a two-sided linear range constraint `lower <= self <= upper`.
    pub fn between(self, lower: impl IntoCoeff, upper: impl IntoCoeff) -> LinearConstraint {
        let lo = match coerce_coeff(lower) {
            Ok(v) => v,
            Err(e) => return LinearConstraint::from_error(e),
        };
        let hi = match coerce_coeff(upper) {
            Ok(v) => v,
            Err(e) => return LinearConstraint::from_error(e),
        };

        self.into_interval(Some(lo), Some(hi))
    }

    /// Creates a ranged linear constraint `self in range` (`lo..=hi`, `lo..`, or `..=hi`).
    #[must_use]
    pub fn in_range(self, range: impl bounds::ConstraintRange) -> LinearConstraint {
        match range.into_raw_linear_range() {
            Ok((lower, upper)) => self.into_interval(lower, upper),
            Err(err) => LinearConstraint::from_error(err),
        }
    }

    /// Returns the accumulated linear `(Var, &Rational)` terms in canonical variable order.
    pub fn terms(&self) -> impl Iterator<Item = (model::Var, &exact::Rational)> + '_ {
        self.terms.iter().map(|(&v, c)| (v, c))
    }

    /// Returns the affine constant offset.
    #[must_use]
    pub const fn offset(&self) -> &exact::Rational {
        &self.constant
    }

    pub(crate) fn into_parts(
        self,
    ) -> Result<(Vec<(model::Var, exact::Rational)>, exact::Rational), model::BuildError> {
        if let Some(err) = self.error {
            return Err(err);
        }

        Ok((self.terms.into_iter().collect(), self.constant))
    }

    pub(super) fn from_error(err: model::BuildError) -> Self {
        Self {
            terms: BTreeMap::new(),
            constant: exact::Rational::ZERO,
            error: Some(err),
        }
    }

    pub(super) fn record_error(&mut self, err: model::BuildError) {
        if self.error.is_none() {
            self.error = Some(err);
        }
    }

    pub(super) fn add_term(&mut self, var: model::Var, coeff: exact::Rational) {
        if self.error.is_some() {
            return;
        }
        insert_term(&mut self.terms, var, coeff);
    }

    pub(super) fn add_expr(&mut self, other: &Self, sign: bool) {
        if let Some(err) = other.error {
            self.record_error(err);
            return;
        }
        if self.error.is_some() {
            return;
        }
        for (&var, coeff) in &other.terms {
            let signed = if sign { coeff.clone() } else { coeff.negated() };
            self.add_term(var, signed);
        }
        self.constant = if sign {
            self.constant.clone() + &other.constant
        } else {
            self.constant.clone() - &other.constant
        };
    }

    pub(super) fn scale_by(&mut self, factor: &exact::Rational) {
        if self.error.is_some() {
            return;
        }
        if factor.is_zero() {
            self.terms.clear();
            self.constant = exact::Rational::ZERO;
            return;
        }
        for val in self.terms.values_mut() {
            *val = val.clone() * factor;
        }
        self.constant = self.constant.clone() * factor;
    }

    fn into_comparison(self, lower_rhs: Option<Self>, upper_rhs: Option<Self>) -> LinearConstraint {
        if let Some(err) = self.error {
            return LinearConstraint::from_error(err);
        }
        match (lower_rhs, upper_rhs) {
            (Some(lo), Some(hi)) if lo == hi => {
                let mut diff = self;
                diff.add_expr(&lo, false);
                if let Some(err) = diff.error {
                    return LinearConstraint::from_error(err);
                }
                let rhs = diff.constant.negated();
                LinearConstraint::new(
                    diff.terms.into_iter().collect(),
                    Some(rhs.clone()),
                    Some(rhs),
                )
            }
            (Some(lo), None) => {
                let mut diff = self;
                diff.add_expr(&lo, false);
                if let Some(err) = diff.error {
                    return LinearConstraint::from_error(err);
                }
                let rhs = diff.constant.negated();
                LinearConstraint::new(diff.terms.into_iter().collect(), Some(rhs), None)
            }
            (None, Some(hi)) => {
                let mut diff = self;
                diff.add_expr(&hi, false);
                if let Some(err) = diff.error {
                    return LinearConstraint::from_error(err);
                }
                let rhs = diff.constant.negated();
                LinearConstraint::new(diff.terms.into_iter().collect(), None, Some(rhs))
            }
            _ => LinearConstraint::from_error(model::BuildError::EmptyBounds),
        }
    }

    fn into_interval(
        self,
        lower: Option<exact::Rational>,
        upper: Option<exact::Rational>,
    ) -> LinearConstraint {
        if let Some(err) = self.error {
            return LinearConstraint::from_error(err);
        }
        if let (Some(lo), Some(hi)) = (&lower, &upper)
            && lo > hi
        {
            return LinearConstraint::from_error(model::BuildError::EmptyBounds);
        }
        let shifted_lo = lower.map(|l| l - &self.constant);
        let shifted_hi = upper.map(|u| u - &self.constant);

        LinearConstraint::new(self.terms.into_iter().collect(), shifted_lo, shifted_hi)
    }
}
