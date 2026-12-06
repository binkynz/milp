//! Incremental [`lp::Solver`] execution, trail management, row appends, and exact helpers.

use std::fmt;

use milp_core::model::{column as core_column, level as core_level};
use milp_core::{clock, domain, invariant};
use milp_lp::solver as lp_solver;

use crate::lp::build;
use crate::{exact, exec, lp, model, solve};

impl lp::Solver {
    pub(crate) fn from_inner(inner: lp_solver::LpSolver) -> Self {
        let model_vars = inner.num_vars();
        let model_rows = inner.num_rows();
        Self {
            inner,
            model_vars,
            model_rows,
        }
    }
}

impl fmt::Debug for lp::Solver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("lp::Solver")
            .field("num_vars", &self.num_vars())
            .field("num_rows", &self.num_rows())
            .field("pivots", &self.pivots())
            .finish_non_exhaustive()
    }
}

impl lp::Solver {
    /// Lowers a pure single-level LP [`model::Model`] into an incremental [`lp::Solver`].
    pub fn from_model(mdl: &model::Model) -> Result<Self, lp::Error> {
        if mdl.num_levels() != 1 {
            return Err(lp::Error::NotPureLp {
                reason: "model has multiple objective levels; only single-level models lower to lp::Solver",
            });
        }
        if !mdl.lazy_specs().is_empty() {
            return Err(lp::Error::NotPureLp {
                reason: "model registers lazy constraint families",
            });
        }
        let problem = mdl.base_problem();
        if !problem.indicators().records().is_empty() {
            return Err(lp::Error::NotPureLp {
                reason: "model contains indicator constraints",
            });
        }

        let mut b = lp::Builder::new();
        let mut lp_vars = Vec::with_capacity(problem.columns().len());
        for (_, col) in problem.columns().iter() {
            if col.integrality() != core_column::Integrality::Continuous {
                return Err(lp::Error::NotPureLp {
                    reason: "model contains integer variables",
                });
            }
            let lower = match col.lower() {
                core_column::Side::Finite(v) => Some(v),
                core_column::Side::Free => None,
            };
            let upper = match col.upper() {
                core_column::Side::Finite(v) => Some(v),
                core_column::Side::Free => None,
            };
            let bounds = bounds_from_sides(lower, upper)?;
            lp_vars.push(b.add_var(bounds)?);
        }

        for (_, row) in problem.rows().iter().take(mdl.num_rows()) {
            let terms: Vec<(lp::Var, i64)> = row
                .terms()
                .iter()
                .map(|&(col_id, coeff)| {
                    let col_idx = usize::try_from(col_id.get()).map_err(|_| lp::Error::Overflow)?;
                    let var = lp_vars.get(col_idx).copied().ok_or(lp::Error::Invariant(
                        solve::InvariantError::new(invariant::Error::new(&"milp::lp::row_column")),
                    ))?;
                    Ok((var, coeff))
                })
                .collect::<Result<_, lp::Error>>()?;
            let (lo, hi) = row.bounds();
            let range = model_range_from_bounds(lo, hi)?;
            b.add_row(terms, range)?;
        }

        let sense = mdl
            .senses()
            .first()
            .copied()
            .unwrap_or(model::Sense::Minimize);
        let level_ref = problem
            .objectives()
            .level(core_level::Id::new(0))
            .ok_or_else(|| {
                lp::Error::Invariant(solve::InvariantError::new(invariant::Error::new(
                    &"milp::lp::level_0",
                )))
            })?;
        let obj = problem
            .objectives()
            .objective(level_ref.objective())
            .ok_or_else(|| {
                lp::Error::Invariant(solve::InvariantError::new(invariant::Error::new(
                    &"milp::lp::objective_0",
                )))
            })?;
        let obj_terms: Vec<(lp::Var, i64)> = obj
            .terms()
            .iter()
            .map(|&(col_id, raw_coeff)| {
                let col_idx = usize::try_from(col_id.get()).map_err(|_| lp::Error::Overflow)?;
                let var = lp_vars.get(col_idx).copied().ok_or(lp::Error::Invariant(
                    solve::InvariantError::new(invariant::Error::new(&"milp::lp::obj_column")),
                ))?;
                let coeff = match sense {
                    model::Sense::Minimize => raw_coeff,
                    model::Sense::Maximize => raw_coeff.checked_neg().ok_or(lp::Error::Overflow)?,
                };
                Ok((var, coeff))
            })
            .collect::<Result<_, lp::Error>>()?;
        let orig_offset_i128 = match sense {
            model::Sense::Minimize => level_ref.offset(),
            model::Sense::Maximize => level_ref
                .offset()
                .checked_neg()
                .ok_or(lp::Error::Overflow)?,
        };
        let orig_offset = i64::try_from(orig_offset_i128).map_err(|_| lp::Error::Overflow)?;
        b.set_objective_with_offset(sense, obj_terms, orig_offset)?;

        let mut built = b.build()?;
        built.model_vars = mdl.num_vars();
        built.model_rows = mdl.num_rows();
        Ok(built)
    }

    /// Maps a [`model::Var`] from the source [`model::Model`] to its [`lp::Var`] handle in this solver.
    #[must_use]
    pub fn var_for(&self, var: model::Var) -> Option<lp::Var> {
        (var.index() < self.model_vars)
            .then(|| self.inner.var(var.index()).map(lp::Var::from_inner))
            .flatten()
    }

    /// Maps a [`model::Constraint`] from the source [`model::Model`] to its [`lp::Row`] handle.
    #[must_use]
    pub fn row_for(&self, constraint: model::Constraint) -> Option<lp::Row> {
        (constraint.index() < self.model_rows)
            .then(|| self.inner.row(constraint.index()).map(lp::Row::from_inner))
            .flatten()
    }

    /// Returns the number of variables in this LP.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.inner.num_vars()
    }

    /// Returns the number of constraint rows in this LP.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.inner.num_rows()
    }

    /// Returns the [`lp::Var`] handle at zero-based index `index`, or `None` if out of range.
    #[must_use]
    pub fn var(&self, index: usize) -> Option<lp::Var> {
        self.inner.var(index).map(lp::Var::from_inner)
    }

    /// Returns the [`lp::Row`] handle at zero-based index `index`, or `None` if out of range.
    #[must_use]
    pub fn row(&self, index: usize) -> Option<lp::Row> {
        self.inner.row(index).map(lp::Row::from_inner)
    }

    /// Returns total dual simplex pivots performed across all solves on this solver.
    #[must_use]
    pub fn pivots(&self) -> u64 {
        self.inner.pivots()
    }

    /// Returns the currently active [`model::Bounds`] of `var`, or `None` if unknown.
    #[must_use]
    pub fn bounds(&self, var: lp::Var) -> Option<model::Bounds> {
        let (lo, hi) = self.inner.bounds(var.to_inner())?;
        let lo_opt = match lo {
            domain::Endpoint::Finite(v) => Some(v),
            domain::Endpoint::Free => None,
        };
        let hi_opt = match hi {
            domain::Endpoint::Finite(v) => Some(v),
            domain::Endpoint::Free => None,
        };

        bounds_from_sides(lo_opt, hi_opt).ok()
    }

    /// Captures an undo-trail [`lp::Mark`] for subsequent bound tightenings.
    #[must_use]
    pub fn mark(&self) -> lp::Mark {
        lp::Mark {
            inner: self.inner.mark(),
        }
    }

    /// Unwinds all trailed bound tightenings made since `mark` while keeping the basis warm.
    pub fn undo(&mut self, mark: lp::Mark) -> Result<(), lp::Error> {
        self.inner.undo(mark.inner).map_err(lp::Error::from)
    }

    /// Tightens one side of `var`'s active interval in place and records it on the undo trail.
    pub fn tighten(
        &mut self,
        var: lp::Var,
        side: lp::Side,
        value: i64,
    ) -> Result<lp::Tightened, lp::Error> {
        self.inner
            .tighten(var.to_inner(), side.to_inner(), value)
            .map(lp::Tightened::from_inner)
            .map_err(lp::Error::from)
    }

    /// Tightens `var`'s lower bound (`x >= lower`).
    pub fn tighten_lower(&mut self, var: lp::Var, lower: i64) -> Result<lp::Tightened, lp::Error> {
        self.tighten(var, lp::Side::Lower, lower)
    }

    /// Tightens `var`'s upper bound (`x <= upper`).
    pub fn tighten_upper(&mut self, var: lp::Var, upper: i64) -> Result<lp::Tightened, lp::Error> {
        self.tighten(var, lp::Side::Upper, upper)
    }

    /// Appends a permanent constraint row warm-started from the current basis.
    pub fn add_row(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, i64)>,
        range: model::Range,
    ) -> Result<lp::Row, lp::Error> {
        let domain_range = build::domain_range_from_model(range)?;
        let mapped = terms.into_iter().map(|(v, c)| (v.to_inner(), c));

        self.inner
            .add_row(mapped, domain_range)
            .map(lp::Row::from_inner)
            .map_err(lp::Error::from)
    }

    /// Appends `sum(a_i * x_i) <= rhs` warm-started from the current basis.
    pub fn add_le(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, i64)>,
        rhs: i64,
    ) -> Result<lp::Row, lp::Error> {
        self.add_row(terms, model::Range::at_most(rhs))
    }

    /// Appends `sum(a_i * x_i) >= rhs` warm-started from the current basis.
    pub fn add_ge(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, i64)>,
        rhs: i64,
    ) -> Result<lp::Row, lp::Error> {
        self.add_row(terms, model::Range::at_least(rhs))
    }

    /// Appends `sum(a_i * x_i) == rhs` warm-started from the current basis.
    pub fn add_eq(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, i64)>,
        rhs: i64,
    ) -> Result<lp::Row, lp::Error> {
        self.add_row(terms, model::Range::equal(rhs))
    }

    /// Appends `sum(a_i * x_i) <= rhs` over exact [`exact::Rational`] values.
    pub fn add_le_rational(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<lp::Row, lp::Error> {
        self.inner
            .add_le_rational(
                terms
                    .into_iter()
                    .map(|(v, r)| (v.to_inner(), r.to_number())),
                rhs.to_number(),
            )
            .map(lp::Row::from_inner)
            .map_err(lp::Error::from)
    }

    /// Appends `sum(a_i * x_i) >= rhs` over exact [`exact::Rational`] values.
    pub fn add_ge_rational(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<lp::Row, lp::Error> {
        self.inner
            .add_ge_rational(
                terms
                    .into_iter()
                    .map(|(v, r)| (v.to_inner(), r.to_number())),
                rhs.to_number(),
            )
            .map(lp::Row::from_inner)
            .map_err(lp::Error::from)
    }

    /// Appends `sum(a_i * x_i) == rhs` over exact [`exact::Rational`] values.
    pub fn add_eq_rational(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<lp::Row, lp::Error> {
        self.inner
            .add_eq_rational(
                terms
                    .into_iter()
                    .map(|(v, r)| (v.to_inner(), r.to_number())),
                rhs.to_number(),
            )
            .map(lp::Row::from_inner)
            .map_err(lp::Error::from)
    }

    /// Solves the current LP warm-started from the active basis.
    pub fn solve(&mut self) -> Result<lp::Outcome, lp::Error> {
        let out = self.inner.solve()?;
        Ok(lp::Outcome::from_inner(&out))
    }

    /// Solves the current LP warm-started from the active basis with a cap of `max_pivots`.
    pub fn solve_with_pivots(&mut self, max_pivots: u32) -> Result<lp::Outcome, lp::Error> {
        let out = self.inner.solve_with_pivots(max_pivots)?;
        Ok(lp::Outcome::from_inner(&out))
    }

    /// Solves the current LP while polling a cooperative [`exec::CancelToken`].
    pub fn solve_with_cancel(
        &mut self,
        max_pivots: u32,
        cancel: &exec::CancelToken,
    ) -> Result<lp::Outcome, lp::Error> {
        let mut clock =
            clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let out = self.inner.solve_with_cancel(
            max_pivots,
            &mut clock,
            Some(cancel.as_core().as_atomic()),
        )?;

        Ok(lp::Outcome::from_inner(&out))
    }
}

fn bounds_from_sides(lower: Option<i64>, upper: Option<i64>) -> Result<model::Bounds, lp::Error> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => model::Bounds::between(lo, hi).map_err(lp::Error::from),
        (Some(lo), None) => model::Bounds::at_least(lo).map_err(lp::Error::from),
        (None, Some(hi)) => model::Bounds::at_most(hi).map_err(lp::Error::from),
        (None, None) => Ok(model::Bounds::free()),
    }
}

fn model_range_from_bounds(
    lower: Option<i64>,
    upper: Option<i64>,
) -> Result<model::Range, lp::Error> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => model::Range::between(lo, hi).map_err(lp::Error::from),
        (Some(lo), None) => Ok(model::Range::at_least(lo)),
        (None, Some(hi)) => Ok(model::Range::at_most(hi)),
        (None, None) => Err(lp::Error::CrossedRange),
    }
}
