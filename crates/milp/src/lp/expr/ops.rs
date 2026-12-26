//! Arithmetic, assignment, iterator, and comparison operator implementations for
//! [`super::LpExpr`] and [`lp::Var`].

use std::iter::Sum;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::{exact, lp, model};

impl From<lp::Var> for super::LpExpr {
    fn from(var: lp::Var) -> Self {
        Self::term(var, exact::Rational::ONE)
    }
}

impl From<&lp::Var> for super::LpExpr {
    fn from(var: &lp::Var) -> Self {
        Self::term(*var, exact::Rational::ONE)
    }
}

impl<C: model::IntoCoeff> FromIterator<(lp::Var, C)> for super::LpExpr {
    fn from_iter<I: IntoIterator<Item = (lp::Var, C)>>(iter: I) -> Self {
        let mut out = Self::zero();
        for (v, c) in iter {
            match model::expr::coerce_coeff(c) {
                Ok(coeff) => out.add_term(v, coeff),
                Err(e) => out.record_error(lp::LpError::Build(e)),
            }
        }
        out
    }
}

impl FromIterator<lp::Var> for super::LpExpr {
    fn from_iter<I: IntoIterator<Item = lp::Var>>(iter: I) -> Self {
        let mut out = Self::zero();
        for v in iter {
            out.add_term(v, exact::Rational::ONE);
        }
        out
    }
}

impl Sum<Self> for super::LpExpr {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        let mut out = Self::zero();
        for item in iter {
            out.add_expr(&item, true);
        }
        out
    }
}

impl Sum<lp::Var> for super::LpExpr {
    fn sum<I: Iterator<Item = lp::Var>>(iter: I) -> Self {
        iter.collect()
    }
}

impl Neg for lp::Var {
    type Output = super::LpExpr;
    fn neg(self) -> Self::Output {
        super::LpExpr::term(self, -exact::Rational::ONE)
    }
}

impl Neg for super::LpExpr {
    type Output = Self;
    fn neg(mut self) -> Self::Output {
        self.scale_by(&(-exact::Rational::ONE));
        self
    }
}

impl Neg for &super::LpExpr {
    type Output = super::LpExpr;
    fn neg(self) -> Self::Output {
        -self.clone()
    }
}

impl Add<Self> for lp::Var {
    type Output = super::LpExpr;
    fn add(self, rhs: Self) -> Self::Output {
        let mut expr = super::LpExpr::from(self);
        expr.add_term(rhs, exact::Rational::ONE);
        expr
    }
}

impl Sub<Self> for lp::Var {
    type Output = super::LpExpr;
    fn sub(self, rhs: Self) -> Self::Output {
        let mut expr = super::LpExpr::from(self);
        expr.add_term(rhs, -exact::Rational::ONE);
        expr
    }
}

impl Add<super::LpExpr> for lp::Var {
    type Output = super::LpExpr;
    fn add(self, rhs: super::LpExpr) -> Self::Output {
        let mut expr = super::LpExpr::from(self);
        expr.add_expr(&rhs, true);
        expr
    }
}

impl Sub<super::LpExpr> for lp::Var {
    type Output = super::LpExpr;
    fn sub(self, rhs: super::LpExpr) -> Self::Output {
        let mut expr = super::LpExpr::from(self);
        expr.add_expr(&rhs, false);
        expr
    }
}

impl Add<lp::Var> for super::LpExpr {
    type Output = Self;
    fn add(mut self, rhs: lp::Var) -> Self::Output {
        self.add_term(rhs, exact::Rational::ONE);
        self
    }
}

impl Sub<lp::Var> for super::LpExpr {
    type Output = Self;
    fn sub(mut self, rhs: lp::Var) -> Self::Output {
        self.add_term(rhs, -exact::Rational::ONE);
        self
    }
}

impl Add<Self> for super::LpExpr {
    type Output = Self;
    fn add(mut self, rhs: Self) -> Self::Output {
        self.add_expr(&rhs, true);
        self
    }
}

impl Sub<Self> for super::LpExpr {
    type Output = Self;
    fn sub(mut self, rhs: Self) -> Self::Output {
        self.add_expr(&rhs, false);
        self
    }
}

impl Add<&Self> for super::LpExpr {
    type Output = Self;
    fn add(mut self, rhs: &Self) -> Self::Output {
        self.add_expr(rhs, true);
        self
    }
}

impl Sub<&Self> for super::LpExpr {
    type Output = Self;
    fn sub(mut self, rhs: &Self) -> Self::Output {
        self.add_expr(rhs, false);
        self
    }
}

impl Add<super::LpExpr> for &super::LpExpr {
    type Output = super::LpExpr;
    fn add(self, rhs: super::LpExpr) -> Self::Output {
        let mut out = self.clone();
        out.add_expr(&rhs, true);
        out
    }
}

impl Sub<super::LpExpr> for &super::LpExpr {
    type Output = super::LpExpr;
    fn sub(self, rhs: super::LpExpr) -> Self::Output {
        let mut out = self.clone();
        out.add_expr(&rhs, false);
        out
    }
}

impl Add<&super::LpExpr> for &super::LpExpr {
    type Output = super::LpExpr;
    fn add(self, rhs: &super::LpExpr) -> Self::Output {
        let mut out = self.clone();
        out.add_expr(rhs, true);
        out
    }
}

impl Sub<&super::LpExpr> for &super::LpExpr {
    type Output = super::LpExpr;
    fn sub(self, rhs: &super::LpExpr) -> Self::Output {
        let mut out = self.clone();
        out.add_expr(rhs, false);
        out
    }
}

impl AddAssign<Self> for super::LpExpr {
    fn add_assign(&mut self, rhs: Self) {
        self.add_expr(&rhs, true);
    }
}

impl AddAssign<&Self> for super::LpExpr {
    fn add_assign(&mut self, rhs: &Self) {
        self.add_expr(rhs, true);
    }
}

impl AddAssign<lp::Var> for super::LpExpr {
    fn add_assign(&mut self, rhs: lp::Var) {
        self.add_term(rhs, exact::Rational::ONE);
    }
}

impl SubAssign<Self> for super::LpExpr {
    fn sub_assign(&mut self, rhs: Self) {
        self.add_expr(&rhs, false);
    }
}

impl SubAssign<&Self> for super::LpExpr {
    fn sub_assign(&mut self, rhs: &Self) {
        self.add_expr(rhs, false);
    }
}

impl SubAssign<lp::Var> for super::LpExpr {
    fn sub_assign(&mut self, rhs: lp::Var) {
        self.add_term(rhs, -exact::Rational::ONE);
    }
}

macro_rules! impl_lp_scalar_ops {
    ($($ty:ty),+ $(,)?) => {$(
        impl Mul<lp::Var> for $ty {
            type Output = super::LpExpr;
            fn mul(self, var: lp::Var) -> Self::Output {
                match model::expr::coerce_coeff(self) {
                    Ok(c) => super::LpExpr::term(var, c),
                    Err(e) => super::LpExpr::from_error(lp::LpError::Build(e)),
                }
            }
        }
        impl Mul<$ty> for lp::Var {
            type Output = super::LpExpr;
            fn mul(self, rhs: $ty) -> Self::Output {
                rhs * self
            }
        }
        impl Mul<super::LpExpr> for $ty {
            type Output = super::LpExpr;
            fn mul(self, mut expr: super::LpExpr) -> Self::Output {
                match model::expr::coerce_coeff(self) {
                    Ok(c) => {
                        expr.scale_by(&c);
                        expr
                    }
                    Err(e) => super::LpExpr::from_error(lp::LpError::Build(e)),
                }
            }
        }
        impl Mul<&super::LpExpr> for $ty {
            type Output = super::LpExpr;
            fn mul(self, expr: &super::LpExpr) -> Self::Output {
                self * expr.clone()
            }
        }
        impl Mul<$ty> for super::LpExpr {
            type Output = super::LpExpr;
            fn mul(self, rhs: $ty) -> Self::Output {
                rhs * self
            }
        }
        impl MulAssign<$ty> for super::LpExpr {
            fn mul_assign(&mut self, scalar: $ty) {
                match model::expr::coerce_coeff(scalar) {
                    Ok(c) => self.scale_by(&c),
                    Err(e) => self.record_error(lp::LpError::Build(e)),
                }
            }
        }
        impl Add<$ty> for lp::Var {
            type Output = super::LpExpr;
            fn add(self, scalar: $ty) -> Self::Output {
                super::LpExpr::from(self) + scalar
            }
        }
        impl Sub<$ty> for lp::Var {
            type Output = super::LpExpr;
            fn sub(self, scalar: $ty) -> Self::Output {
                super::LpExpr::from(self) - scalar
            }
        }
        impl Add<lp::Var> for $ty {
            type Output = super::LpExpr;
            fn add(self, var: lp::Var) -> Self::Output {
                super::LpExpr::from(var) + self
            }
        }
        impl Sub<lp::Var> for $ty {
            type Output = super::LpExpr;
            fn sub(self, var: lp::Var) -> Self::Output {
                match model::expr::coerce_coeff(self) {
                    Ok(c) => super::LpExpr::constant(c) - var,
                    Err(e) => super::LpExpr::from_error(lp::LpError::Build(e)),
                }
            }
        }
        impl Add<$ty> for super::LpExpr {
            type Output = super::LpExpr;
            fn add(mut self, scalar: $ty) -> Self::Output {
                match model::expr::coerce_coeff(scalar) {
                    Ok(c) => {
                        if self.error.is_none() {
                            self.constant = self.constant + c;
                        }
                        self
                    }
                    Err(e) => super::LpExpr::from_error(lp::LpError::Build(e)),
                }
            }
        }
        impl Sub<$ty> for super::LpExpr {
            type Output = super::LpExpr;
            fn sub(mut self, scalar: $ty) -> Self::Output {
                match model::expr::coerce_coeff(scalar) {
                    Ok(c) => {
                        if self.error.is_none() {
                            self.constant = self.constant - c;
                        }
                        self
                    }
                    Err(e) => super::LpExpr::from_error(lp::LpError::Build(e)),
                }
            }
        }
        impl Add<super::LpExpr> for $ty {
            type Output = super::LpExpr;
            fn add(self, expr: super::LpExpr) -> Self::Output {
                expr + self
            }
        }
        impl Sub<super::LpExpr> for $ty {
            type Output = super::LpExpr;
            fn sub(self, expr: super::LpExpr) -> Self::Output {
                match model::expr::coerce_coeff(self) {
                    Ok(c) => super::LpExpr::constant(c) - expr,
                    Err(e) => super::LpExpr::from_error(lp::LpError::Build(e)),
                }
            }
        }
    )+};
}

impl_lp_scalar_ops!(
    i64,
    f64,
    exact::Rational,
    &exact::Rational,
    exact::Decimal,
    &exact::Decimal
);

impl lp::Var {
    /// Builds `self <= rhs`.
    #[must_use]
    pub fn le(self, rhs: impl super::IntoLpRhs) -> super::LpRowSpec {
        super::LpExpr::from(self).le(rhs)
    }

    /// Builds `self >= rhs`.
    #[must_use]
    pub fn ge(self, rhs: impl super::IntoLpRhs) -> super::LpRowSpec {
        super::LpExpr::from(self).ge(rhs)
    }

    /// Builds `self == rhs`.
    #[must_use]
    pub fn eq(self, rhs: impl super::IntoLpRhs) -> super::LpRowSpec {
        super::LpExpr::from(self).eq(rhs)
    }

    /// Builds `lower <= self <= upper`.
    #[must_use]
    pub fn between(
        self,
        lower: impl model::IntoCoeff,
        upper: impl model::IntoCoeff,
    ) -> super::LpRowSpec {
        super::LpExpr::from(self).between(lower, upper)
    }

    /// Builds `self in range`.
    #[must_use]
    pub fn in_range(self, range: impl model::ConstraintRange) -> super::LpRowSpec {
        super::LpExpr::from(self).in_range(range)
    }
}
