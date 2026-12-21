//! Arithmetic, assignment, and comparison operator implementations for [`LinearExpr`] and [`model::Var`].

use std::iter::Sum;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::constraints::LinearConstraint;
use super::{IntoCoeff, IntoRhs, LinearExpr, coerce_coeff};
use crate::model::bounds;
use crate::{exact, model};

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
