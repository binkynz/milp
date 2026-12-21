//! Affine linear expressions, operator overloading, and row specifications for `milp::lp`.

use std::collections::BTreeMap;
use std::ops::{Add, Mul, Neg, Sub};

use crate::{exact, model};

/// Affine linear expression over incremental [`super::Var`] handles.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LpExpr {
    terms: BTreeMap<super::Var, exact::Rational>,
    constant: exact::Rational,
    error: Option<super::LpError>,
}

impl LpExpr {
    /// Additive zero expression.
    #[must_use]
    pub fn zero() -> Self {
        Self::default()
    }

    /// Single scaled variable term `coeff * var`.
    #[must_use]
    pub fn term(var: super::Var, coeff: exact::Rational) -> Self {
        let mut expr = Self::zero();
        expr.add_term(var, coeff);
        expr
    }

    /// Builds `self <= rhs` row specification.
    pub fn le(self, rhs: impl model::IntoCoeff) -> LpRowSpec {
        self.into_interval(None, Some(model::expr::coerce_coeff(rhs)))
    }

    /// Builds `self >= rhs` row specification.
    pub fn ge(self, rhs: impl model::IntoCoeff) -> LpRowSpec {
        self.into_interval(Some(model::expr::coerce_coeff(rhs)), None)
    }

    /// Builds `self == rhs` row specification.
    pub fn eq(self, rhs: impl model::IntoCoeff) -> LpRowSpec {
        match model::expr::coerce_coeff(rhs) {
            Ok(v) => self.into_interval(Some(Ok(v.clone())), Some(Ok(v))),
            Err(e) => LpRowSpec::from_error(e.into()),
        }
    }

    /// Builds `lower <= self <= upper` row specification.
    pub fn between(self, lower: impl model::IntoCoeff, upper: impl model::IntoCoeff) -> LpRowSpec {
        self.into_interval(
            Some(model::expr::coerce_coeff(lower)),
            Some(model::expr::coerce_coeff(upper)),
        )
    }

    pub(crate) fn into_parts(
        self,
    ) -> Result<(Vec<(super::Var, exact::Rational)>, exact::Rational), super::LpError> {
        if let Some(err) = self.error {
            return Err(err);
        }
        Ok((self.terms.into_iter().collect(), self.constant))
    }

    fn add_term(&mut self, var: super::Var, coeff: exact::Rational) {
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

    fn add_expr(&mut self, other: &Self, positive: bool) {
        if let Some(ref err) = other.error {
            if self.error.is_none() {
                self.error = Some(err.clone());
            }
            return;
        }
        for (&v, c) in &other.terms {
            let signed = if positive { c.clone() } else { c.negated() };
            self.add_term(v, signed);
        }
        self.constant = if positive {
            self.constant.clone() + &other.constant
        } else {
            self.constant.clone() - &other.constant
        };
    }

    fn into_interval(
        self,
        lower: Option<Result<exact::Rational, model::BuildError>>,
        upper: Option<Result<exact::Rational, model::BuildError>>,
    ) -> LpRowSpec {
        if let Some(err) = self.error {
            return LpRowSpec::from_error(err);
        }
        let lo = match lower {
            Some(Ok(v)) => Some(v - &self.constant),
            Some(Err(e)) => return LpRowSpec::from_error(e.into()),
            None => None,
        };
        let hi = match upper {
            Some(Ok(v)) => Some(v - &self.constant),
            Some(Err(e)) => return LpRowSpec::from_error(e.into()),
            None => None,
        };
        if let (Some(l), Some(h)) = (&lo, &hi)
            && l > h
        {
            return LpRowSpec::from_error(super::LpError::Build(model::BuildError::EmptyBounds));
        }

        LpRowSpec {
            terms: self.terms.into_iter().collect(),
            lower: lo,
            upper: hi,
            error: None,
        }
    }
}

impl From<super::Var> for LpExpr {
    fn from(var: super::Var) -> Self {
        Self::term(var, exact::Rational::ONE)
    }
}

impl Neg for super::Var {
    type Output = LpExpr;
    fn neg(self) -> Self::Output {
        LpExpr::term(self, -exact::Rational::ONE)
    }
}

impl Neg for LpExpr {
    type Output = Self;
    fn neg(mut self) -> Self::Output {
        for c in self.terms.values_mut() {
            *c = c.negated();
        }
        self.constant = self.constant.negated();
        self
    }
}

impl Add<Self> for super::Var {
    type Output = LpExpr;
    fn add(self, rhs: Self) -> Self::Output {
        let mut expr = LpExpr::from(self);
        expr.add_term(rhs, exact::Rational::ONE);
        expr
    }
}

impl Sub<Self> for super::Var {
    type Output = LpExpr;
    fn sub(self, rhs: Self) -> Self::Output {
        let mut expr = LpExpr::from(self);
        expr.add_term(rhs, -exact::Rational::ONE);
        expr
    }
}

impl Add<LpExpr> for super::Var {
    type Output = LpExpr;
    fn add(self, rhs: LpExpr) -> Self::Output {
        let mut expr = LpExpr::from(self);
        expr.add_expr(&rhs, true);
        expr
    }
}

impl Sub<LpExpr> for super::Var {
    type Output = LpExpr;
    fn sub(self, rhs: LpExpr) -> Self::Output {
        let mut expr = LpExpr::from(self);
        expr.add_expr(&rhs, false);
        expr
    }
}

impl Add<super::Var> for LpExpr {
    type Output = Self;
    fn add(mut self, rhs: super::Var) -> Self::Output {
        self.add_term(rhs, exact::Rational::ONE);
        self
    }
}

impl Sub<super::Var> for LpExpr {
    type Output = Self;
    fn sub(mut self, rhs: super::Var) -> Self::Output {
        self.add_term(rhs, -exact::Rational::ONE);
        self
    }
}

impl Add<Self> for LpExpr {
    type Output = Self;
    fn add(mut self, rhs: Self) -> Self::Output {
        self.add_expr(&rhs, true);
        self
    }
}

impl Sub<Self> for LpExpr {
    type Output = Self;
    fn sub(mut self, rhs: Self) -> Self::Output {
        self.add_expr(&rhs, false);
        self
    }
}

macro_rules! impl_lp_scalar_mul {
    ($($ty:ty),+ $(,)?) => {$(
        impl Mul<super::Var> for $ty {
            type Output = LpExpr;
            fn mul(self, var: super::Var) -> Self::Output {
                match model::expr::coerce_coeff(self) {
                    Ok(c) => LpExpr::term(var, c),
                    Err(e) => LpExpr {
                        error: Some(super::LpError::Build(e)),
                        ..LpExpr::default()
                    },
                }
            }
        }
        impl Mul<$ty> for super::Var {
            type Output = LpExpr;
            fn mul(self, rhs: $ty) -> Self::Output {
                rhs * self
            }
        }
        impl Mul<LpExpr> for $ty {
            type Output = LpExpr;
            fn mul(self, mut expr: LpExpr) -> Self::Output {
                match model::expr::coerce_coeff(self) {
                    Ok(c) => {
                        if expr.error.is_some() {
                            return expr;
                        }
                        if c.is_zero() {
                            expr.terms.clear();
                            expr.constant = exact::Rational::ZERO;
                            return expr;
                        }
                        for val in expr.terms.values_mut() {
                            *val = val.clone() * &c;
                        }
                        expr.constant = expr.constant * &c;
                        expr
                    }
                    Err(e) => LpExpr {
                        error: Some(super::LpError::Build(e)),
                        ..LpExpr::default()
                    },
                }
            }
        }
        impl Mul<$ty> for LpExpr {
            type Output = LpExpr;
            fn mul(self, rhs: $ty) -> Self::Output {
                rhs * self
            }
        }
    )+};
}

impl_lp_scalar_mul!(
    i64,
    f64,
    exact::Rational,
    &exact::Rational,
    exact::Decimal,
    &exact::Decimal
);

impl super::Var {
    /// Builds `self <= rhs`.
    pub fn le(self, rhs: impl model::IntoCoeff) -> LpRowSpec {
        LpExpr::from(self).le(rhs)
    }

    /// Builds `self >= rhs`.
    pub fn ge(self, rhs: impl model::IntoCoeff) -> LpRowSpec {
        LpExpr::from(self).ge(rhs)
    }

    /// Builds `self == rhs`.
    pub fn eq(self, rhs: impl model::IntoCoeff) -> LpRowSpec {
        LpExpr::from(self).eq(rhs)
    }
}

/// Validated linear constraint specification for [`super::LpModel`] and
/// [`super::LpSolver::add_row`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LpRowSpec {
    terms: Vec<(super::Var, exact::Rational)>,
    lower: Option<exact::Rational>,
    upper: Option<exact::Rational>,
    error: Option<super::LpError>,
}

pub(super) type LpRowParts = (
    Vec<(super::Var, exact::Rational)>,
    Option<exact::Rational>,
    Option<exact::Rational>,
);

impl LpRowSpec {
    fn from_error(err: super::LpError) -> Self {
        Self {
            terms: Vec::new(),
            lower: None,
            upper: None,
            error: Some(err),
        }
    }

    pub(crate) fn into_parts(self) -> Result<LpRowParts, super::LpError> {
        if let Some(err) = self.error {
            return Err(err);
        }
        Ok((self.terms, self.lower, self.upper))
    }
}
