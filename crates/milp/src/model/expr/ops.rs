//! Arithmetic, assignment, and comparison operator implementations for [`super::LinearExpr`] and [`model::Var`].

use std::iter::Sum;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::constraints;
use super::{IntoCoeff, IntoRhs};
use crate::model::bounds;
use crate::{exact, model};

impl From<model::Var> for super::LinearExpr {
    fn from(var: model::Var) -> Self {
        Self::term(var, exact::Rational::ONE)
    }
}

impl From<&model::Var> for super::LinearExpr {
    fn from(var: &model::Var) -> Self {
        Self::term(*var, exact::Rational::ONE)
    }
}

impl<C: IntoCoeff> FromIterator<(model::Var, C)> for super::LinearExpr {
    fn from_iter<I: IntoIterator<Item = (model::Var, C)>>(iter: I) -> Self {
        Self::sum(iter)
    }
}

impl FromIterator<model::Var> for super::LinearExpr {
    fn from_iter<I: IntoIterator<Item = model::Var>>(iter: I) -> Self {
        Self::sum(iter)
    }
}

impl Sum<Self> for super::LinearExpr {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        let mut out = Self::zero();
        for item in iter {
            out.add_expr(&item, true);
        }
        out
    }
}

impl Sum<model::Var> for super::LinearExpr {
    fn sum<I: Iterator<Item = model::Var>>(iter: I) -> Self {
        Self::sum(iter)
    }
}

impl Neg for model::Var {
    type Output = super::LinearExpr;

    fn neg(self) -> Self::Output {
        super::LinearExpr::term(self, -exact::Rational::ONE)
    }
}

impl Neg for super::LinearExpr {
    type Output = Self;

    fn neg(mut self) -> Self::Output {
        self.scale_by(&(-exact::Rational::ONE));
        self
    }
}

impl Neg for &super::LinearExpr {
    type Output = super::LinearExpr;

    fn neg(self) -> Self::Output {
        -self.clone()
    }
}

impl Add<Self> for model::Var {
    type Output = super::LinearExpr;

    fn add(self, rhs: Self) -> Self::Output {
        let mut expr = super::LinearExpr::from(self);
        expr.add_term(rhs, exact::Rational::ONE);
        expr
    }
}

impl Sub<Self> for model::Var {
    type Output = super::LinearExpr;

    fn sub(self, rhs: Self) -> Self::Output {
        let mut expr = super::LinearExpr::from(self);
        expr.add_term(rhs, -exact::Rational::ONE);
        expr
    }
}

impl Add<super::LinearExpr> for model::Var {
    type Output = super::LinearExpr;

    fn add(self, rhs: super::LinearExpr) -> Self::Output {
        let mut expr = super::LinearExpr::from(self);
        expr.add_expr(&rhs, true);
        expr
    }
}

impl Sub<super::LinearExpr> for model::Var {
    type Output = super::LinearExpr;

    fn sub(self, rhs: super::LinearExpr) -> Self::Output {
        let mut expr = super::LinearExpr::from(self);
        expr.add_expr(&rhs, false);
        expr
    }
}

impl Add<model::Var> for super::LinearExpr {
    type Output = Self;

    fn add(mut self, rhs: model::Var) -> Self::Output {
        self.add_term(rhs, exact::Rational::ONE);
        self
    }
}

impl Sub<model::Var> for super::LinearExpr {
    type Output = Self;

    fn sub(mut self, rhs: model::Var) -> Self::Output {
        self.add_term(rhs, -exact::Rational::ONE);
        self
    }
}

impl Add<Self> for super::LinearExpr {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self::Output {
        self.add_expr(&rhs, true);
        self
    }
}

impl Sub<Self> for super::LinearExpr {
    type Output = Self;

    fn sub(mut self, rhs: Self) -> Self::Output {
        self.add_expr(&rhs, false);
        self
    }
}

impl Add<&Self> for super::LinearExpr {
    type Output = Self;

    fn add(mut self, rhs: &Self) -> Self::Output {
        self.add_expr(rhs, true);
        self
    }
}

impl Sub<&Self> for super::LinearExpr {
    type Output = Self;

    fn sub(mut self, rhs: &Self) -> Self::Output {
        self.add_expr(rhs, false);
        self
    }
}

impl Add<super::LinearExpr> for &super::LinearExpr {
    type Output = super::LinearExpr;

    fn add(self, rhs: super::LinearExpr) -> Self::Output {
        let mut out = self.clone();
        out.add_expr(&rhs, true);
        out
    }
}

impl Sub<super::LinearExpr> for &super::LinearExpr {
    type Output = super::LinearExpr;

    fn sub(self, rhs: super::LinearExpr) -> Self::Output {
        let mut out = self.clone();
        out.add_expr(&rhs, false);
        out
    }
}

impl Add<&super::LinearExpr> for &super::LinearExpr {
    type Output = super::LinearExpr;

    fn add(self, rhs: &super::LinearExpr) -> Self::Output {
        let mut out = self.clone();
        out.add_expr(rhs, true);
        out
    }
}

impl Sub<&super::LinearExpr> for &super::LinearExpr {
    type Output = super::LinearExpr;

    fn sub(self, rhs: &super::LinearExpr) -> Self::Output {
        let mut out = self.clone();
        out.add_expr(rhs, false);
        out
    }
}

impl AddAssign<Self> for super::LinearExpr {
    fn add_assign(&mut self, rhs: Self) {
        self.add_expr(&rhs, true);
    }
}

impl AddAssign<&Self> for super::LinearExpr {
    fn add_assign(&mut self, rhs: &Self) {
        self.add_expr(rhs, true);
    }
}

impl AddAssign<model::Var> for super::LinearExpr {
    fn add_assign(&mut self, rhs: model::Var) {
        self.add_term(rhs, exact::Rational::ONE);
    }
}

impl SubAssign<Self> for super::LinearExpr {
    fn sub_assign(&mut self, rhs: Self) {
        self.add_expr(&rhs, false);
    }
}

impl SubAssign<&Self> for super::LinearExpr {
    fn sub_assign(&mut self, rhs: &Self) {
        self.add_expr(rhs, false);
    }
}

impl SubAssign<model::Var> for super::LinearExpr {
    fn sub_assign(&mut self, rhs: model::Var) {
        self.add_term(rhs, -exact::Rational::ONE);
    }
}

macro_rules! impl_scalar_ops {
    ($($ty:ty),+ $(,)?) => {$(
        impl Mul<model::Var> for $ty {
            type Output = super::LinearExpr;

            fn mul(self, var: model::Var) -> Self::Output {
                match super::coerce_coeff(self) {
                    Ok(c) => super::LinearExpr::term(var, c),
                    Err(e) => super::LinearExpr::from_error(e),
                }
            }
        }

        impl Mul<$ty> for model::Var {
            type Output = super::LinearExpr;

            fn mul(self, scalar: $ty) -> Self::Output {
                match super::coerce_coeff(scalar) {
                    Ok(c) => super::LinearExpr::term(self, c),
                    Err(e) => super::LinearExpr::from_error(e),
                }
            }
        }

        impl Mul<super::LinearExpr> for $ty {
            type Output = super::LinearExpr;

            fn mul(self, mut expr: super::LinearExpr) -> Self::Output {
                match super::coerce_coeff(self) {
                    Ok(c) => {
                        expr.scale_by(&c);
                        expr
                    }
                    Err(e) => super::LinearExpr::from_error(e),
                }
            }
        }

        impl Mul<&super::LinearExpr> for $ty {
            type Output = super::LinearExpr;

            fn mul(self, expr: &super::LinearExpr) -> Self::Output {
                self * expr.clone()
            }
        }

        impl Mul<$ty> for super::LinearExpr {
            type Output = super::LinearExpr;

            fn mul(mut self, scalar: $ty) -> Self::Output {
                match super::coerce_coeff(scalar) {
                    Ok(c) => {
                        self.scale_by(&c);
                        self
                    }
                    Err(e) => super::LinearExpr::from_error(e),
                }
            }
        }

        impl MulAssign<$ty> for super::LinearExpr {
            fn mul_assign(&mut self, scalar: $ty) {
                match super::coerce_coeff(scalar) {
                    Ok(c) => self.scale_by(&c),
                    Err(e) => self.record_error(e),
                }
            }
        }

        impl Add<$ty> for model::Var {
            type Output = super::LinearExpr;

            fn add(self, scalar: $ty) -> Self::Output {
                super::LinearExpr::from(self) + scalar
            }
        }

        impl Sub<$ty> for model::Var {
            type Output = super::LinearExpr;

            fn sub(self, scalar: $ty) -> Self::Output {
                super::LinearExpr::from(self) - scalar
            }
        }

        impl Add<model::Var> for $ty {
            type Output = super::LinearExpr;

            fn add(self, var: model::Var) -> Self::Output {
                super::LinearExpr::from(var) + self
            }
        }

        impl Sub<model::Var> for $ty {
            type Output = super::LinearExpr;

            fn sub(self, var: model::Var) -> Self::Output {
                match super::coerce_coeff(self) {
                    Ok(c) => super::LinearExpr::constant(c) - var,
                    Err(e) => super::LinearExpr::from_error(e),
                }
            }
        }

        impl Add<$ty> for super::LinearExpr {
            type Output = super::LinearExpr;

            fn add(mut self, scalar: $ty) -> Self::Output {
                match super::coerce_coeff(scalar) {
                    Ok(c) => {
                        if self.error.is_none() {
                            self.constant = self.constant + c;
                        }
                        self
                    }
                    Err(e) => super::LinearExpr::from_error(e),
                }
            }
        }

        impl Sub<$ty> for super::LinearExpr {
            type Output = super::LinearExpr;

            fn sub(mut self, scalar: $ty) -> Self::Output {
                match super::coerce_coeff(scalar) {
                    Ok(c) => {
                        if self.error.is_none() {
                            self.constant = self.constant - c;
                        }
                        self
                    }
                    Err(e) => super::LinearExpr::from_error(e),
                }
            }
        }

        impl Add<super::LinearExpr> for $ty {
            type Output = super::LinearExpr;

            fn add(self, expr: super::LinearExpr) -> Self::Output {
                expr + self
            }
        }

        impl Sub<super::LinearExpr> for $ty {
            type Output = super::LinearExpr;

            fn sub(self, expr: super::LinearExpr) -> Self::Output {
                match super::coerce_coeff(self) {
                    Ok(c) => super::LinearExpr::constant(c) - expr,
                    Err(e) => super::LinearExpr::from_error(e),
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
    pub fn le(self, rhs: impl IntoRhs) -> constraints::LinearConstraint {
        super::LinearExpr::from(self).le(rhs)
    }

    /// Builds `self >= rhs`.
    #[must_use]
    pub fn ge(self, rhs: impl IntoRhs) -> constraints::LinearConstraint {
        super::LinearExpr::from(self).ge(rhs)
    }

    /// Builds `self == rhs`.
    #[must_use]
    pub fn eq(self, rhs: impl IntoRhs) -> constraints::LinearConstraint {
        super::LinearExpr::from(self).eq(rhs)
    }

    /// Builds `lower <= self <= upper`.
    pub fn between(
        self,
        lower: impl IntoCoeff,
        upper: impl IntoCoeff,
    ) -> constraints::LinearConstraint {
        super::LinearExpr::from(self).between(lower, upper)
    }

    /// Builds `self in range`.
    #[must_use]
    pub fn in_range(self, range: impl bounds::ConstraintRange) -> constraints::LinearConstraint {
        super::LinearExpr::from(self).in_range(range)
    }
}
