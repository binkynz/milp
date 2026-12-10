//! Ergonomic exact linear expression and constraint operator DSL.
//!
//! Supports scalar-variable multiplication (`2 * x`, `x * 2`, `Rational * x`, `Decimal * x`,
//! `0.5 * x`), linear addition and subtraction (`2 * x + y`, `-x`, `expr + 5`), slice/iterator
//! sums (`[(x, 2), (y, 1)]`, `vars.iter().copied()`), exact linear comparisons via `.le`/`.ge`/`.eq`/`.between`,
//! native [`Trigger`] implications (`z.is_zero().implies(x.le(0))`, [`IndicatorConstraint`]),
//! native binary cardinality constraints ([`CardinalityConstraint`]), and the [`crate::constraint!`] macro.

use std::collections::BTreeMap;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::model::bounds;
use crate::{exact, model};

/// Sealed scalar coefficient conversion (`i64`, `f64`, [`exact::Rational`], [`exact::Decimal`]).
pub trait IntoCoeff: sealed_coeff::Sealed {}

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

    fn from_error(err: model::BuildError) -> Self {
        Self {
            terms: BTreeMap::new(),
            constant: exact::Rational::ZERO,
            error: Some(err),
        }
    }

    fn record_error(&mut self, err: model::BuildError) {
        if self.error.is_none() {
            self.error = Some(err);
        }
    }

    fn add_term(&mut self, var: model::Var, coeff: exact::Rational) {
        if coeff.is_zero() || self.error.is_some() {
            return;
        }
        let next = match self.terms.remove(&var) {
            Some(prev) => prev + coeff,
            None => coeff,
        };
        if !next.is_zero() {
            self.terms.insert(var, next);
        }
    }

    fn add_expr(&mut self, other: &Self, sign: bool) {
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

    fn scale_by(&mut self, factor: &exact::Rational) {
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

impl From<model::Var> for LinearExpr {
    fn from(var: model::Var) -> Self {
        Self::term(var, exact::Rational::ONE)
    }
}

impl From<&model::Var> for LinearExpr {
    fn from(var: &model::Var) -> Self {
        Self::term(*var, exact::Rational::ONE)
    }
}

impl<C: IntoCoeff> FromIterator<(model::Var, C)> for LinearExpr {
    fn from_iter<I: IntoIterator<Item = (model::Var, C)>>(iter: I) -> Self {
        Self::sum(iter)
    }
}

impl FromIterator<model::Var> for LinearExpr {
    fn from_iter<I: IntoIterator<Item = model::Var>>(iter: I) -> Self {
        Self::sum(iter)
    }
}

impl Sum<Self> for LinearExpr {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        let mut out = Self::zero();
        for item in iter {
            out.add_expr(&item, true);
        }
        out
    }
}

impl Sum<model::Var> for LinearExpr {
    fn sum<I: Iterator<Item = model::Var>>(iter: I) -> Self {
        Self::sum(iter)
    }
}

impl Neg for model::Var {
    type Output = LinearExpr;

    fn neg(self) -> Self::Output {
        LinearExpr::term(self, -exact::Rational::ONE)
    }
}

impl Neg for LinearExpr {
    type Output = Self;

    fn neg(mut self) -> Self::Output {
        self.scale_by(&(-exact::Rational::ONE));
        self
    }
}

impl Neg for &LinearExpr {
    type Output = LinearExpr;

    fn neg(self) -> Self::Output {
        -self.clone()
    }
}

impl Add<Self> for model::Var {
    type Output = LinearExpr;

    fn add(self, rhs: Self) -> Self::Output {
        let mut expr = LinearExpr::from(self);
        expr.add_term(rhs, exact::Rational::ONE);
        expr
    }
}

impl Sub<Self> for model::Var {
    type Output = LinearExpr;

    fn sub(self, rhs: Self) -> Self::Output {
        let mut expr = LinearExpr::from(self);
        expr.add_term(rhs, -exact::Rational::ONE);
        expr
    }
}

impl Add<LinearExpr> for model::Var {
    type Output = LinearExpr;

    fn add(self, rhs: LinearExpr) -> Self::Output {
        let mut expr = LinearExpr::from(self);
        expr.add_expr(&rhs, true);
        expr
    }
}

impl Sub<LinearExpr> for model::Var {
    type Output = LinearExpr;

    fn sub(self, rhs: LinearExpr) -> Self::Output {
        let mut expr = LinearExpr::from(self);
        expr.add_expr(&rhs, false);
        expr
    }
}

impl Add<model::Var> for LinearExpr {
    type Output = Self;

    fn add(mut self, rhs: model::Var) -> Self::Output {
        self.add_term(rhs, exact::Rational::ONE);
        self
    }
}

impl Sub<model::Var> for LinearExpr {
    type Output = Self;

    fn sub(mut self, rhs: model::Var) -> Self::Output {
        self.add_term(rhs, -exact::Rational::ONE);
        self
    }
}

impl Add<Self> for LinearExpr {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self::Output {
        self.add_expr(&rhs, true);
        self
    }
}

impl Sub<Self> for LinearExpr {
    type Output = Self;

    fn sub(mut self, rhs: Self) -> Self::Output {
        self.add_expr(&rhs, false);
        self
    }
}

impl Add<&Self> for LinearExpr {
    type Output = Self;

    fn add(mut self, rhs: &Self) -> Self::Output {
        self.add_expr(rhs, true);
        self
    }
}

impl Sub<&Self> for LinearExpr {
    type Output = Self;

    fn sub(mut self, rhs: &Self) -> Self::Output {
        self.add_expr(rhs, false);
        self
    }
}

impl Add<LinearExpr> for &LinearExpr {
    type Output = LinearExpr;

    fn add(self, rhs: LinearExpr) -> Self::Output {
        let mut out = self.clone();
        out.add_expr(&rhs, true);
        out
    }
}

impl Sub<LinearExpr> for &LinearExpr {
    type Output = LinearExpr;

    fn sub(self, rhs: LinearExpr) -> Self::Output {
        let mut out = self.clone();
        out.add_expr(&rhs, false);
        out
    }
}

impl Add<&Self> for &LinearExpr {
    type Output = LinearExpr;

    fn add(self, rhs: &Self) -> Self::Output {
        let mut out = self.clone();
        out.add_expr(rhs, true);
        out
    }
}

impl Sub<&Self> for &LinearExpr {
    type Output = LinearExpr;

    fn sub(self, rhs: &Self) -> Self::Output {
        let mut out = self.clone();
        out.add_expr(rhs, false);
        out
    }
}

impl AddAssign<Self> for LinearExpr {
    fn add_assign(&mut self, rhs: Self) {
        self.add_expr(&rhs, true);
    }
}

impl AddAssign<&Self> for LinearExpr {
    fn add_assign(&mut self, rhs: &Self) {
        self.add_expr(rhs, true);
    }
}

impl AddAssign<model::Var> for LinearExpr {
    fn add_assign(&mut self, rhs: model::Var) {
        self.add_term(rhs, exact::Rational::ONE);
    }
}

impl SubAssign<Self> for LinearExpr {
    fn sub_assign(&mut self, rhs: Self) {
        self.add_expr(&rhs, false);
    }
}

impl SubAssign<&Self> for LinearExpr {
    fn sub_assign(&mut self, rhs: &Self) {
        self.add_expr(rhs, false);
    }
}

impl SubAssign<model::Var> for LinearExpr {
    fn sub_assign(&mut self, rhs: model::Var) {
        self.add_term(rhs, -exact::Rational::ONE);
    }
}

macro_rules! impl_scalar_ops {
    ($($ty:ty),+ $(,)?) => {$(
        impl Mul<model::Var> for $ty {
            type Output = LinearExpr;

            fn mul(self, var: model::Var) -> Self::Output {
                match coerce_coeff(self) {
                    Ok(c) => LinearExpr::term(var, c),
                    Err(e) => LinearExpr::from_error(e),
                }
            }
        }

        impl Mul<$ty> for model::Var {
            type Output = LinearExpr;

            fn mul(self, scalar: $ty) -> Self::Output {
                match coerce_coeff(scalar) {
                    Ok(c) => LinearExpr::term(self, c),
                    Err(e) => LinearExpr::from_error(e),
                }
            }
        }

        impl Mul<LinearExpr> for $ty {
            type Output = LinearExpr;

            fn mul(self, mut expr: LinearExpr) -> Self::Output {
                match coerce_coeff(self) {
                    Ok(c) => {
                        expr.scale_by(&c);
                        expr
                    }
                    Err(e) => LinearExpr::from_error(e),
                }
            }
        }

        impl Mul<&LinearExpr> for $ty {
            type Output = LinearExpr;

            fn mul(self, expr: &LinearExpr) -> Self::Output {
                self * expr.clone()
            }
        }

        impl Mul<$ty> for LinearExpr {
            type Output = LinearExpr;

            fn mul(mut self, scalar: $ty) -> Self::Output {
                match coerce_coeff(scalar) {
                    Ok(c) => {
                        self.scale_by(&c);
                        self
                    }
                    Err(e) => LinearExpr::from_error(e),
                }
            }
        }

        impl MulAssign<$ty> for LinearExpr {
            fn mul_assign(&mut self, scalar: $ty) {
                match coerce_coeff(scalar) {
                    Ok(c) => self.scale_by(&c),
                    Err(e) => self.record_error(e),
                }
            }
        }

        impl Add<$ty> for model::Var {
            type Output = LinearExpr;

            fn add(self, scalar: $ty) -> Self::Output {
                LinearExpr::from(self) + scalar
            }
        }

        impl Sub<$ty> for model::Var {
            type Output = LinearExpr;

            fn sub(self, scalar: $ty) -> Self::Output {
                LinearExpr::from(self) - scalar
            }
        }

        impl Add<model::Var> for $ty {
            type Output = LinearExpr;

            fn add(self, var: model::Var) -> Self::Output {
                LinearExpr::from(var) + self
            }
        }

        impl Sub<model::Var> for $ty {
            type Output = LinearExpr;

            fn sub(self, var: model::Var) -> Self::Output {
                match coerce_coeff(self) {
                    Ok(c) => LinearExpr::constant(c) - var,
                    Err(e) => LinearExpr::from_error(e),
                }
            }
        }

        impl Add<$ty> for LinearExpr {
            type Output = LinearExpr;

            fn add(mut self, scalar: $ty) -> Self::Output {
                match coerce_coeff(scalar) {
                    Ok(c) => {
                        if self.error.is_none() {
                            self.constant = self.constant + c;
                        }
                        self
                    }
                    Err(e) => LinearExpr::from_error(e),
                }
            }
        }

        impl Sub<$ty> for LinearExpr {
            type Output = LinearExpr;

            fn sub(mut self, scalar: $ty) -> Self::Output {
                match coerce_coeff(scalar) {
                    Ok(c) => {
                        if self.error.is_none() {
                            self.constant = self.constant - c;
                        }
                        self
                    }
                    Err(e) => LinearExpr::from_error(e),
                }
            }
        }

        impl Add<LinearExpr> for $ty {
            type Output = LinearExpr;

            fn add(self, expr: LinearExpr) -> Self::Output {
                expr + self
            }
        }

        impl Sub<LinearExpr> for $ty {
            type Output = LinearExpr;

            fn sub(self, expr: LinearExpr) -> Self::Output {
                match coerce_coeff(self) {
                    Ok(c) => LinearExpr::constant(c) - expr,
                    Err(e) => LinearExpr::from_error(e),
                }
            }
        }
    )+};
}

impl_scalar_ops!(
    i64,
    f64,
    exact::Rational,
    &exact::Rational,
    exact::Decimal,
    &exact::Decimal
);

impl model::Var {
    /// Builds `self <= rhs`.
    #[must_use]
    pub fn le(self, rhs: impl IntoRhs) -> LinearConstraint {
        LinearExpr::from(self).le(rhs)
    }

    /// Builds `self >= rhs`.
    #[must_use]
    pub fn ge(self, rhs: impl IntoRhs) -> LinearConstraint {
        LinearExpr::from(self).ge(rhs)
    }

    /// Builds `self == rhs`.
    #[must_use]
    pub fn eq(self, rhs: impl IntoRhs) -> LinearConstraint {
        LinearExpr::from(self).eq(rhs)
    }

    /// Builds `lower <= self <= upper`.
    pub fn between(self, lower: impl IntoCoeff, upper: impl IntoCoeff) -> LinearConstraint {
        LinearExpr::from(self).between(lower, upper)
    }

    /// Builds `self in range`.
    #[must_use]
    pub fn in_range(self, range: impl bounds::ConstraintRange) -> LinearConstraint {
        LinearExpr::from(self).in_range(range)
    }
}

/// Validated linear constraint specification `lower <= a^T x <= upper`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearConstraint {
    terms: Vec<(model::Var, exact::Rational)>,
    lower: Option<exact::Rational>,
    upper: Option<exact::Rational>,
    error: Option<model::BuildError>,
}

pub(crate) type LinearConstraintParts = (
    Vec<(model::Var, exact::Rational)>,
    Option<exact::Rational>,
    Option<exact::Rational>,
);

impl LinearConstraint {
    fn new(
        terms: Vec<(model::Var, exact::Rational)>,
        lower: Option<exact::Rational>,
        upper: Option<exact::Rational>,
    ) -> Self {
        Self {
            terms,
            lower,
            upper,
            error: None,
        }
    }

    fn from_error(err: model::BuildError) -> Self {
        Self {
            terms: Vec::new(),
            lower: None,
            upper: None,
            error: Some(err),
        }
    }

    pub(crate) fn into_parts(self) -> Result<LinearConstraintParts, model::BuildError> {
        if let Some(err) = self.error {
            return Err(err);
        }

        Ok((self.terms, self.lower, self.upper))
    }

    /// Returns the linear `(Var, &Rational)` terms in canonical variable order.
    pub fn terms(&self) -> &[(model::Var, exact::Rational)] {
        &self.terms
    }

    /// Returns the inclusive rational lower bound, if any.
    #[must_use]
    pub const fn lower(&self) -> Option<&exact::Rational> {
        self.lower.as_ref()
    }

    /// Returns the inclusive rational upper bound, if any.
    #[must_use]
    pub const fn upper(&self) -> Option<&exact::Rational> {
        self.upper.as_ref()
    }
}

/// Constructs `lhs <= rhs` from any [`IntoLinearExpr`] and right-hand side [`IntoRhs`].
#[must_use]
pub fn le(lhs: impl IntoLinearExpr, rhs: impl IntoRhs) -> LinearConstraint {
    lhs.into_linear_expr().le(rhs)
}

/// Constructs `lhs >= rhs` from any [`IntoLinearExpr`] and right-hand side [`IntoRhs`].
#[must_use]
pub fn ge(lhs: impl IntoLinearExpr, rhs: impl IntoRhs) -> LinearConstraint {
    lhs.into_linear_expr().ge(rhs)
}

/// Constructs `lhs == rhs` from any [`IntoLinearExpr`] and right-hand side [`IntoRhs`].
#[must_use]
pub fn eq(lhs: impl IntoLinearExpr, rhs: impl IntoRhs) -> LinearConstraint {
    lhs.into_linear_expr().eq(rhs)
}

/// Constructs `lhs in range` (`lo..=hi`, `lo..`, or `..=hi`) from any [`IntoLinearExpr`].
#[must_use]
pub fn range(lhs: impl IntoLinearExpr, bounds: impl bounds::ConstraintRange) -> LinearConstraint {
    lhs.into_linear_expr().in_range(bounds)
}

/// Sums any [`IntoLinearExpr`] slice, array, or iterator into a [`LinearExpr`].
#[must_use]
pub fn sum(input: impl IntoLinearExpr) -> LinearExpr {
    LinearExpr::sum(input)
}

/// Binary literal activation trigger (`var == 0` or `var == 1`) for an indicator constraint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Trigger {
    literal: model::Var,
    active_on: model::ActiveOn,
}

impl Trigger {
    /// Constructs an activation trigger matching `literal == active_on`.
    #[must_use]
    pub const fn new(literal: model::Var, active_on: model::ActiveOn) -> Self {
        Self { literal, active_on }
    }

    /// Returns the trigger binary variable.
    #[must_use]
    pub const fn literal(self) -> model::Var {
        self.literal
    }

    /// Returns the required polarity ([`ActiveOn::Zero`](model::ActiveOn::Zero) or
    /// [`ActiveOn::One`](model::ActiveOn::One)).
    #[must_use]
    pub const fn active_on(self) -> model::ActiveOn {
        self.active_on
    }

    /// Builds a forward indicator constraint `self => consequence`
    /// ([`IndicatorMode::If`](model::IndicatorMode::If)).
    #[must_use]
    pub const fn implies(self, consequence: LinearConstraint) -> IndicatorConstraint {
        IndicatorConstraint::new(self, model::IndicatorMode::If, consequence)
    }

    /// Builds a reverse indicator constraint `consequence => self`
    /// ([`IndicatorMode::OnlyIf`](model::IndicatorMode::OnlyIf)).
    #[must_use]
    pub const fn only_if(self, consequence: LinearConstraint) -> IndicatorConstraint {
        IndicatorConstraint::new(self, model::IndicatorMode::OnlyIf, consequence)
    }

    /// Builds a biconditional indicator constraint `self <=> consequence`
    /// ([`IndicatorMode::Iff`](model::IndicatorMode::Iff)).
    #[must_use]
    pub const fn iff(self, consequence: LinearConstraint) -> IndicatorConstraint {
        IndicatorConstraint::new(self, model::IndicatorMode::Iff, consequence)
    }
}

impl From<(model::Var, model::ActiveOn)> for Trigger {
    fn from((literal, active_on): (model::Var, model::ActiveOn)) -> Self {
        Self::new(literal, active_on)
    }
}

/// Conditional indicator constraint linking a binary [`Trigger`] to a [`LinearConstraint`]
/// consequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndicatorConstraint {
    trigger: Trigger,
    mode: model::IndicatorMode,
    consequence: LinearConstraint,
}

impl IndicatorConstraint {
    /// Constructs an indicator constraint linking `trigger` to `consequence` under `mode`.
    #[must_use]
    pub const fn new(
        trigger: Trigger,
        mode: model::IndicatorMode,
        consequence: LinearConstraint,
    ) -> Self {
        Self {
            trigger,
            mode,
            consequence,
        }
    }

    /// Overrides the logical implication [`IndicatorMode`](model::IndicatorMode).
    #[must_use]
    pub const fn with_mode(mut self, mode: model::IndicatorMode) -> Self {
        self.mode = mode;
        self
    }

    /// Returns the binary trigger.
    #[must_use]
    pub const fn trigger(&self) -> Trigger {
        self.trigger
    }

    /// Returns the logical implication mode.
    #[must_use]
    pub const fn mode(&self) -> model::IndicatorMode {
        self.mode
    }

    /// Returns the consequence linear constraint.
    #[must_use]
    pub const fn consequence(&self) -> &LinearConstraint {
        &self.consequence
    }

    pub(crate) fn into_parts(
        self,
    ) -> Result<(Trigger, model::IndicatorMode, LinearConstraintParts), model::BuildError> {
        let parts = self.consequence.into_parts()?;

        Ok((self.trigger, self.mode, parts))
    }
}

/// Native binary cardinality constraint `Σ vars ⋛ rhs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardinalityConstraint {
    vars: Vec<model::Var>,
    sense: model::CardinalitySense,
    rhs: u32,
}

impl CardinalityConstraint {
    /// Constructs a native binary cardinality constraint over `vars`.
    #[must_use]
    pub fn new(
        vars: impl IntoIterator<Item = model::Var>,
        sense: model::CardinalitySense,
        rhs: u32,
    ) -> Self {
        Self {
            vars: vars.into_iter().collect(),
            sense,
            rhs,
        }
    }

    /// Constructs `Σ vars <= rhs`.
    #[must_use]
    pub fn at_most(vars: impl IntoIterator<Item = model::Var>, rhs: u32) -> Self {
        Self::new(vars, model::CardinalitySense::AtMost, rhs)
    }

    /// Constructs `Σ vars >= rhs`.
    #[must_use]
    pub fn at_least(vars: impl IntoIterator<Item = model::Var>, rhs: u32) -> Self {
        Self::new(vars, model::CardinalitySense::AtLeast, rhs)
    }

    /// Constructs `Σ vars == rhs`.
    #[must_use]
    pub fn equal(vars: impl IntoIterator<Item = model::Var>, rhs: u32) -> Self {
        Self::new(vars, model::CardinalitySense::Equal, rhs)
    }

    /// Returns the participating binary variables.
    #[must_use]
    pub fn vars(&self) -> &[model::Var] {
        &self.vars
    }

    /// Returns the cardinality comparison sense.
    #[must_use]
    pub const fn sense(&self) -> model::CardinalitySense {
        self.sense
    }

    /// Returns the integer right-hand side bound.
    #[must_use]
    pub const fn rhs(&self) -> u32 {
        self.rhs
    }
}

/// Sealed constraint representation accepted by [`Model::constrain`](model::Model::constrain) and
/// [`Model::constrain_all`](model::Model::constrain_all).
pub trait IntoConstraint: sealed_constraint::Sealed {}

mod sealed_constraint {
    use crate::model;

    pub trait Sealed {
        fn into_pending(self) -> Result<model::LoweredConstraint, model::BuildError>;
    }

    impl Sealed for super::LinearConstraint {
        fn into_pending(self) -> Result<model::LoweredConstraint, model::BuildError> {
            let (terms, lower, upper) = self.into_parts()?;

            Ok(model::LoweredConstraint(model::PendingConstraint::Linear {
                terms,
                lower,
                upper,
            }))
        }
    }

    impl Sealed for super::IndicatorConstraint {
        fn into_pending(self) -> Result<model::LoweredConstraint, model::BuildError> {
            let (trigger, mode, (terms, lower, upper)) = self.into_parts()?;

            Ok(model::LoweredConstraint(
                model::PendingConstraint::Indicator {
                    literal: trigger.literal(),
                    active_on: trigger.active_on(),
                    mode,
                    terms,
                    lower,
                    upper,
                },
            ))
        }
    }

    impl Sealed for super::CardinalityConstraint {
        fn into_pending(self) -> Result<model::LoweredConstraint, model::BuildError> {
            Ok(model::LoweredConstraint(
                model::PendingConstraint::Cardinality {
                    vars: self.vars,
                    sense: self.sense,
                    rhs: self.rhs,
                },
            ))
        }
    }
}

impl IntoConstraint for LinearConstraint {}
impl IntoConstraint for IndicatorConstraint {}
impl IntoConstraint for CardinalityConstraint {}
