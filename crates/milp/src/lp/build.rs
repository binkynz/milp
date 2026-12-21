//! Model construction and pure-LP lowering onto [`milp_lp::ExactLpSession`].

use milp_core::scale;
use milp_exact::number;

use crate::{exact, lp, model, options};

struct PendingLpVar {
    lower: Option<exact::Rational>,
    upper: Option<exact::Rational>,
}

struct PendingLpRow {
    terms: Vec<(lp::Var, exact::Rational)>,
    lower: Option<exact::Rational>,
    upper: Option<exact::Rational>,
}

struct PendingLpObj {
    sense: model::Sense,
    terms: Vec<(lp::Var, exact::Rational)>,
    constant: exact::Rational,
}

/// Incremental exact linear programming formulation builder.
#[derive(Default)]
pub struct LpModel {
    vars: Vec<PendingLpVar>,
    rows: Vec<PendingLpRow>,
    objective: Option<PendingLpObj>,
}

impl LpModel {
    /// Creates an empty incremental LP builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a continuous variable with bounds (`0..=10`, `0..`, `0.0..=1.5`, `..`, etc.).
    pub fn real_var(&mut self, bounds: impl model::RealBounds) -> Result<lp::Var, lp::LpError> {
        let raw = model::extract_real_bounds(bounds)?;
        let slot = u32::try_from(self.vars.len()).map_err(|_| lp::LpError::Overflow)?;
        self.vars.push(PendingLpVar {
            lower: raw.lower,
            upper: raw.upper,
        });
        Ok(lp::Var::from_slot(slot))
    }

    /// Alias for [`LpModel::real_var`] adding a variable over `0..`, `0..=10`, etc.
    pub fn var(&mut self, bounds: impl model::RealBounds) -> Result<lp::Var, lp::LpError> {
        self.real_var(bounds)
    }

    /// Adds a non-negative continuous variable (`x >= 0`).
    pub fn nonneg_var(&mut self) -> Result<lp::Var, lp::LpError> {
        self.real_var(0..)
    }

    /// Adds an unconstrained free continuous variable (`-∞ < x < +∞`).
    pub fn free_var(&mut self) -> Result<lp::Var, lp::LpError> {
        self.real_var(..)
    }

    /// Adds a linear constraint constructed via `.le`, `.ge`, `.eq`, or `.between`.
    pub fn constrain(&mut self, row: lp::LpRowSpec) -> Result<lp::Row, lp::LpError> {
        let (terms, lower, upper) = row.into_parts()?;
        let slot = u32::try_from(self.rows.len()).map_err(|_| lp::LpError::Overflow)?;
        self.rows.push(PendingLpRow {
            terms,
            lower,
            upper,
        });
        Ok(lp::Row::from_slot(slot))
    }

    /// Adds `terms <= rhs`.
    pub fn add_le<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::LpError> {
        self.add_raw_row(terms, None, Some(rhs))
    }

    /// Adds `terms >= rhs`.
    pub fn add_ge<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::LpError> {
        self.add_raw_row(terms, Some(rhs), None)
    }

    /// Adds `terms == rhs`.
    pub fn add_eq<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::LpError> {
        self.add_raw_row(terms, Some(rhs.clone()), Some(rhs))
    }

    /// Adds `lower <= terms <= upper`.
    pub fn add_range<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        lower: T,
        upper: T,
    ) -> Result<lp::Row, lp::LpError> {
        self.add_raw_row(terms, Some(lower), Some(upper))
    }

    fn add_raw_row<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        lower: Option<T>,
        upper: Option<T>,
    ) -> Result<lp::Row, lp::LpError> {
        let rat_terms: Vec<(lp::Var, exact::Rational)> = terms
            .into_iter()
            .map(|(v, c)| (v, exact::into_scalar_value(c).into_rational()))
            .collect();
        let lo = lower.map(|l| exact::into_scalar_value(l).into_rational());
        let hi = upper.map(|u| exact::into_scalar_value(u).into_rational());
        if let (Some(l), Some(h)) = (&lo, &hi)
            && l > h
        {
            return Err(lp::LpError::Build(model::BuildError::EmptyBounds));
        }
        let slot = u32::try_from(self.rows.len()).map_err(|_| lp::LpError::Overflow)?;
        self.rows.push(PendingLpRow {
            terms: rat_terms,
            lower: lo,
            upper: hi,
        });
        Ok(lp::Row::from_slot(slot))
    }

    /// Sets the minimization objective from an [`lp::LpExpr`].
    pub fn minimize(&mut self, expr: impl Into<lp::LpExpr>) -> Result<(), lp::LpError> {
        let (terms, constant) = expr.into().into_parts()?;
        self.objective = Some(PendingLpObj {
            sense: model::Sense::Minimize,
            terms,
            constant,
        });
        Ok(())
    }

    /// Sets the maximization objective from an [`lp::LpExpr`].
    pub fn maximize(&mut self, expr: impl Into<lp::LpExpr>) -> Result<(), lp::LpError> {
        let (terms, constant) = expr.into().into_parts()?;
        self.objective = Some(PendingLpObj {
            sense: model::Sense::Maximize,
            terms,
            constant,
        });
        Ok(())
    }

    /// Sets the LP objective from explicit sense and scalar `(var, coeff)` terms.
    pub fn set_objective<T: exact::Scalar>(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
    ) -> Result<(), lp::LpError> {
        let rat_terms = terms
            .into_iter()
            .map(|(v, c)| (v, exact::into_scalar_value(c).into_rational()))
            .collect();
        self.objective = Some(PendingLpObj {
            sense,
            terms: rat_terms,
            constant: exact::Rational::ZERO,
        });
        Ok(())
    }

    /// Validates all bounds, rows, and objective and creates an incremental [`lp::LpSolver`].
    pub fn build(self) -> Result<lp::LpSolver, lp::LpError> {
        let var_bounds: Vec<(Option<number::Rational>, Option<number::Rational>)> = self
            .vars
            .into_iter()
            .map(|v| {
                (
                    v.lower.map(exact::Rational::into_number),
                    v.upper.map(exact::Rational::into_number),
                )
            })
            .collect();
        let rows: Vec<milp_lp::session::RationalRowSpec> = self
            .rows
            .into_iter()
            .map(|r| {
                let terms = r
                    .terms
                    .into_iter()
                    .map(|(v, c)| (v.to_lp(), c.into_number()))
                    .collect();
                (
                    terms,
                    r.lower.map(exact::Rational::into_number),
                    r.upper.map(exact::Rational::into_number),
                )
            })
            .collect();
        let obj = self.objective.unwrap_or(PendingLpObj {
            sense: model::Sense::Minimize,
            terms: Vec::new(),
            constant: exact::Rational::ZERO,
        });
        let obj_terms: Vec<(milp_lp::Var, number::Rational)> = obj
            .terms
            .into_iter()
            .map(|(v, c)| (v.to_lp(), c.into_number()))
            .collect();
        let derived = default_simplex_policy()?;
        let session = milp_lp::ExactLpSession::from_rational(
            &var_bounds,
            &rows,
            lp::sense_to_lp(obj.sense),
            &obj_terms,
            obj.constant.as_number(),
            derived,
        )
        .map_err(lp::LpError::from_lp)?;
        let model_vars = session.num_vars();
        let model_rows = session.num_rows();
        Ok(lp::LpSolver::from_session(session, model_vars, model_rows))
    }
}

pub(super) fn build_from_scaled_spec(
    spec: &scale::ScaledSpec,
) -> Result<lp::LpSolver, lp::LpError> {
    let derived = default_simplex_policy()?;
    let session =
        milp_lp::ExactLpSession::from_scaled_spec(spec, derived).map_err(lp::LpError::from_lp)?;
    let model_vars = session.num_vars();
    let model_rows = session.num_rows();
    Ok(lp::LpSolver::from_session(session, model_vars, model_rows))
}

pub(super) fn build_from_built(built: &model::BuiltModel) -> Result<lp::LpSolver, lp::LpError> {
    if !built.lazy_callbacks().is_empty() {
        return Err(lp::LpError::NotPureLp {
            reason: "model registers dynamic lazy callbacks",
        });
    }
    let derived = default_simplex_policy()?;
    let session = milp_lp::ExactLpSession::from_problem(built.core_problem(), derived)
        .map_err(lp::LpError::from_lp)?;
    Ok(lp::LpSolver::from_session(
        session,
        built.num_vars(),
        built.num_rows(),
    ))
}

fn default_simplex_policy() -> Result<milp_simplex::policy::SimplexPolicy, lp::LpError> {
    options::derive::derive_policies(&options::Options::default(), None)
        .map(|d| d.simplex)
        .map_err(|e| lp::LpError::Simplex {
            detail: e.to_string(),
        })
}
