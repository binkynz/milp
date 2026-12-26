//! Affine linear expressions and row specifications for `milp::lp`.

use std::collections::BTreeMap;

use crate::{exact, model};

mod ops;

/// Sealed right-hand side accepted by `.le(rhs)`, `.ge(rhs)`, and `.eq(rhs)` on [`super::Var`]
/// and [`LpExpr`].
pub trait IntoLpRhs: sealed_rhs::Sealed {}

mod sealed_rhs {
    use crate::{exact, lp, model};

    pub trait Sealed {
        fn into_lp_rhs_expr(self) -> super::LpExpr;
    }

    impl Sealed for i64 {
        fn into_lp_rhs_expr(self) -> super::LpExpr {
            super::LpExpr::constant(exact::Rational::from_i64(self))
        }
    }

    impl Sealed for f64 {
        fn into_lp_rhs_expr(self) -> super::LpExpr {
            match exact::Rational::from_f64_literal(self) {
                Ok(c) => super::LpExpr::constant(c),
                Err(_) => {
                    super::LpExpr::from_error(lp::LpError::Build(model::BuildError::NonFiniteFloat))
                }
            }
        }
    }

    impl Sealed for exact::Rational {
        fn into_lp_rhs_expr(self) -> super::LpExpr {
            super::LpExpr::constant(self)
        }
    }

    impl Sealed for &exact::Rational {
        fn into_lp_rhs_expr(self) -> super::LpExpr {
            super::LpExpr::constant(self.clone())
        }
    }

    impl Sealed for exact::Decimal {
        fn into_lp_rhs_expr(self) -> super::LpExpr {
            super::LpExpr::constant(self.to_rational())
        }
    }

    impl Sealed for &exact::Decimal {
        fn into_lp_rhs_expr(self) -> super::LpExpr {
            super::LpExpr::constant(self.to_rational())
        }
    }

    impl Sealed for lp::Var {
        fn into_lp_rhs_expr(self) -> super::LpExpr {
            super::LpExpr::from(self)
        }
    }

    impl Sealed for &lp::Var {
        fn into_lp_rhs_expr(self) -> super::LpExpr {
            super::LpExpr::from(*self)
        }
    }

    impl Sealed for super::LpExpr {
        fn into_lp_rhs_expr(self) -> super::LpExpr {
            self
        }
    }

    impl Sealed for &super::LpExpr {
        fn into_lp_rhs_expr(self) -> super::LpExpr {
            self.clone()
        }
    }
}

impl IntoLpRhs for i64 {}
impl IntoLpRhs for f64 {}
impl IntoLpRhs for exact::Rational {}
impl IntoLpRhs for &exact::Rational {}
impl IntoLpRhs for exact::Decimal {}
impl IntoLpRhs for &exact::Decimal {}
impl IntoLpRhs for super::Var {}
impl IntoLpRhs for &super::Var {}
impl IntoLpRhs for LpExpr {}
impl IntoLpRhs for &LpExpr {}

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
    pub fn term(var: super::Var, coeff: exact::Rational) -> Self {
        let mut expr = Self::zero();
        expr.add_term(var, coeff);
        expr
    }

    /// Builds `self <= rhs` row specification.
    #[must_use]
    pub fn le(self, rhs: impl IntoLpRhs) -> LpRowSpec {
        self.into_comparison(None, Some(rhs.into_lp_rhs_expr()))
    }

    /// Builds `self >= rhs` row specification.
    #[must_use]
    pub fn ge(self, rhs: impl IntoLpRhs) -> LpRowSpec {
        self.into_comparison(Some(rhs.into_lp_rhs_expr()), None)
    }

    /// Builds `self == rhs` row specification.
    #[must_use]
    pub fn eq(self, rhs: impl IntoLpRhs) -> LpRowSpec {
        let rhs_expr = rhs.into_lp_rhs_expr();
        self.into_comparison(Some(rhs_expr.clone()), Some(rhs_expr))
    }

    /// Builds `lower <= self <= upper` row specification.
    #[must_use]
    pub fn between(self, lower: impl model::IntoCoeff, upper: impl model::IntoCoeff) -> LpRowSpec {
        self.into_interval(
            Some(model::expr::coerce_coeff(lower)),
            Some(model::expr::coerce_coeff(upper)),
        )
    }

    /// Builds a ranged row specification `self in range` (`lo..=hi`, `lo..`, or `..=hi`).
    #[must_use]
    pub fn in_range(self, range: impl model::ConstraintRange) -> LpRowSpec {
        match range.into_raw_linear_range() {
            Ok((lower, upper)) => self.into_interval(lower.map(Ok), upper.map(Ok)),
            Err(err) => LpRowSpec::from_error(err.into()),
        }
    }

    pub(crate) fn into_parts(
        self,
    ) -> Result<(Vec<(super::Var, exact::Rational)>, exact::Rational), super::LpError> {
        if let Some(err) = self.error {
            return Err(err);
        }
        Ok((self.terms.into_iter().collect(), self.constant))
    }

    fn from_error(err: super::LpError) -> Self {
        Self {
            terms: BTreeMap::new(),
            constant: exact::Rational::ZERO,
            error: Some(err),
        }
    }

    fn record_error(&mut self, err: super::LpError) {
        if self.error.is_none() {
            self.error = Some(err);
        }
    }

    fn add_term(&mut self, var: super::Var, coeff: exact::Rational) {
        if self.error.is_some() {
            return;
        }
        model::expr::insert_term(&mut self.terms, var, coeff);
    }

    fn add_expr(&mut self, other: &Self, positive: bool) {
        if let Some(ref err) = other.error {
            self.record_error(err.clone());
            return;
        }
        if self.error.is_some() {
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

    fn into_comparison(self, lower_rhs: Option<Self>, upper_rhs: Option<Self>) -> LpRowSpec {
        if let Some(err) = self.error {
            return LpRowSpec::from_error(err);
        }
        match (lower_rhs, upper_rhs) {
            (Some(lo), Some(hi)) if lo == hi => {
                let mut diff = self;
                diff.add_expr(&lo, false);
                if let Some(err) = diff.error {
                    return LpRowSpec::from_error(err);
                }
                let rhs = diff.constant.negated();
                LpRowSpec::new(
                    diff.terms.into_iter().collect(),
                    Some(rhs.clone()),
                    Some(rhs),
                )
            }
            (Some(lo), None) => {
                let mut diff = self;
                diff.add_expr(&lo, false);
                if let Some(err) = diff.error {
                    return LpRowSpec::from_error(err);
                }
                let rhs = diff.constant.negated();
                LpRowSpec::new(diff.terms.into_iter().collect(), Some(rhs), None)
            }
            (None, Some(hi)) => {
                let mut diff = self;
                diff.add_expr(&hi, false);
                if let Some(err) = diff.error {
                    return LpRowSpec::from_error(err);
                }
                let rhs = diff.constant.negated();
                LpRowSpec::new(diff.terms.into_iter().collect(), None, Some(rhs))
            }
            _ => LpRowSpec::from_error(super::LpError::Build(model::BuildError::EmptyBounds)),
        }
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

        LpRowSpec::new(self.terms.into_iter().collect(), lo, hi)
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
    const fn new(
        terms: Vec<(super::Var, exact::Rational)>,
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
