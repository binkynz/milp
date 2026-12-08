//! Incremental bound tightening, row appending, undo trail, and warm-start basis operations on
//! [`solver::LpSolver`].

use milp_core::{domain, invariant as core_invariant, raw};
use milp_exact::number;
use milp_simplex::bound as simplex_bound;
use milp_simplex::engine::{basis as simplex_basis, cut as simplex_cut};
use milp_simplex::model::{column as simplex_column, row as simplex_row, term as simplex_term};

use crate::solver::{builder, direct, rebuild, row_scale};
use crate::{basis, solver};

impl solver::LpSolver {
    /// Returns the number of structural variables in this LP.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.engine.cols.len()
    }

    /// Returns the number of constraint rows currently in this LP.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.engine.rows.len()
    }

    /// Returns the [`solver::Var`] handle for zero-based variable slot `index`, or `None` if out
    /// of range.
    #[must_use]
    pub fn var(&self, index: usize) -> Option<solver::Var> {
        (index < self.engine.cols.len())
            .then(|| u32::try_from(index).ok().map(solver::Var::from_slot))
            .flatten()
    }

    /// Returns the [`solver::Row`] handle for zero-based row slot `index`, or `None` if out of
    /// range.
    #[must_use]
    pub fn row(&self, index: usize) -> Option<solver::Row> {
        (index < self.engine.rows.len())
            .then(|| u32::try_from(index).ok().map(solver::Row::from_slot))
            .flatten()
    }

    /// Returns the active [`solver::LpOptions`].
    #[must_use]
    pub const fn options(&self) -> solver::LpOptions {
        self.config.options
    }

    /// Returns total dual simplex pivots performed across all solves on this solver.
    #[must_use]
    pub fn pivots(&self) -> u64 {
        self.engine.pivots()
    }

    /// Returns the currently active `(lower, upper)` endpoints of `var`, or `None` if unknown.
    #[must_use]
    pub fn bounds(&self, var: solver::Var) -> Option<(domain::Endpoint, domain::Endpoint)> {
        self.trail.bounds.get(var.index()).copied()
    }

    /// Replaces the linear objective (resetting offset to zero) and rebuilds the underlying simplex
    /// engine while preserving all active bounds, constraints, and warm-starting from the previous
    /// basis statuses.
    pub fn set_objective(
        &mut self,
        sense: raw::RawSense,
        terms: impl IntoIterator<Item = (solver::Var, i64)>,
    ) -> Result<(), solver::LpError> {
        self.replace_objective_warm(sense, terms)
    }

    /// Captures an opaque basis snapshot of the current basis.
    #[must_use]
    pub fn basis_snapshot(&self, retention: basis::WeightRetention) -> basis::BasisSnapshot {
        basis::BasisSnapshot::from_simplex(self.engine.simplex.basis(retention.to_simplex()))
    }

    /// Restores a previously captured [`basis::BasisSnapshot`] for warm-starting.
    pub fn load_basis(&mut self, snapshot: &basis::BasisSnapshot) -> Result<(), solver::LpError> {
        self.engine
            .simplex
            .load(snapshot.as_simplex())
            .map_err(basis::BasisError::from_simplex)?;

        Ok(())
    }

    /// Loads `snapshot` via [`solver::LpSolver::load_basis`] when lineage matches, or adapts its
    /// column and base row statuses onto extended formulations with newly appended rows (`Basic`
    /// slacks).
    pub fn load_basis_or_adapt(
        &mut self,
        snapshot: &basis::BasisSnapshot,
    ) -> Result<(), solver::LpError> {
        match self.load_basis(snapshot) {
            Err(solver::LpError::Basis(
                basis::BasisError::Foreign | basis::BasisError::TooManyRows { .. },
            )) => {}
            other => return other,
        }

        let model = self.engine.simplex.model();
        let ncols = usize::try_from(model.columns()).map_err(|_| {
            solver::LpError::Invariant(core_invariant::Error::new(&"milp_lp::solver::adapt_ncols"))
        })?;
        let nrows = usize::try_from(model.rows()).map_err(|_| {
            solver::LpError::Invariant(core_invariant::Error::new(&"milp_lp::solver::adapt_nrows"))
        })?;

        struct SolverAdaptDefaults<'a>(&'a solver::LpSolver);

        impl basis::AdaptColumnDefaults for SolverAdaptDefaults<'_> {
            fn col_is_fixed(&self, col_slot: usize) -> bool {
                self.0.trail.bounds.get(col_slot).is_some_and(|&(lo, hi)| {
                    match (lo.finite(), hi.finite()) {
                        (Some(l), Some(u)) => l == u,
                        _ => false,
                    }
                })
            }

            fn nonbasic_col(&self, col_slot: usize) -> simplex_basis::Status {
                match self.0.trail.bounds.get(col_slot) {
                    Some(&(lo, hi)) if lo.is_free() && hi.finite().is_some() => {
                        simplex_basis::Status::Upper
                    }
                    _ => simplex_basis::Status::Lower,
                }
            }

            fn nonbasic_row(&self, row_slot: usize) -> simplex_basis::Status {
                match self.0.engine.rows.get(row_slot).map(|meta| meta.range) {
                    Some(simplex_row::Range::AtMost(_)) => simplex_basis::Status::Upper,
                    _ => simplex_basis::Status::Lower,
                }
            }
        }

        let statuses =
            basis::build_adapted_statuses(snapshot, ncols, nrows, &SolverAdaptDefaults(self))?;
        let adapted = simplex_basis::Snapshot::from_statuses(model, &statuses)
            .map_err(basis::BasisError::from_simplex)?;
        self.engine
            .simplex
            .load(&adapted)
            .map_err(basis::BasisError::from_simplex)?;

        Ok(())
    }

    /// Returns the stored [`basis::VarBasisStatus`] of `var` inside `snapshot`, or `None` if
    /// unknown.
    #[must_use]
    pub fn basis_var_status(
        &self,
        snapshot: &basis::BasisSnapshot,
        var: solver::Var,
    ) -> Option<basis::VarBasisStatus> {
        let meta = self.engine.cols.get(var.index())?;

        snapshot.col_status(meta.id)
    }

    /// Returns the stored [`basis::VarBasisStatus`] of `row` inside `snapshot`, or `None` if
    /// unknown.
    #[must_use]
    pub fn basis_row_status(
        &self,
        snapshot: &basis::BasisSnapshot,
        row: solver::Row,
    ) -> Option<basis::VarBasisStatus> {
        let meta = self.engine.rows.get(row.index())?;

        snapshot.row_status(meta.id)
    }

    /// Captures an opaque snapshot of the adaptive simplex crossover selectors.
    #[must_use]
    pub fn crossover_snapshot(&self) -> basis::CrossoverSnapshot {
        basis::CrossoverSnapshot::from_simplex(self.engine.simplex.crossover_snapshot())
    }

    /// Restores adaptive simplex crossover selectors from `snapshot`.
    pub fn restore_crossover(&mut self, snapshot: &basis::CrossoverSnapshot) {
        self.engine.simplex.restore_crossover(snapshot.as_simplex());
    }

    /// Captures an undo-trail [`solver::Mark`] for subsequent bound tightenings.
    #[must_use]
    pub fn mark(&self) -> solver::Mark {
        self.trail.mark(
            self.config.solver_id,
            self.engine.simplex.mark(),
            self.engine.generation,
        )
    }

    /// Unwinds all trailed bound tightenings made since `mark` while keeping the basis warm.
    pub fn undo(&mut self, mark: solver::Mark) -> Result<(), solver::LpError> {
        if !self.trail.validate_mark(self.config.solver_id, mark) {
            return Err(solver::LpError::StaleMark);
        }

        if mark.engine_gen == self.engine.generation {
            self.engine
                .simplex
                .undo(mark.engine_mark)
                .map_err(|_| solver::LpError::StaleMark)?;
            self.trail.pop_to(mark.top_len);
            return Ok(());
        }

        let restored = self.trail.preview_restored(mark.top_len);
        let pending_rows = self.engine.pending_rows();
        let (rebuilt_engine, rebuilt_cols, rebuilt_rows) = rebuild::build_engine_from_state(
            &restored,
            &pending_rows,
            &self.objective.costs_min,
            0,
            self.config.options,
        )?;
        self.trail.entries.truncate(mark.top_len);
        self.trail.bounds = restored;
        self.engine
            .replace(rebuilt_engine, rebuilt_cols, rebuilt_rows);

        Ok(())
    }

    /// Tightens one side of `var`'s active interval in place and records it on the undo trail.
    pub fn tighten(
        &mut self,
        var: solver::Var,
        side: solver::Side,
        value: i64,
    ) -> Result<solver::Tightened, solver::LpError> {
        let idx = var.index();
        let Some(cur) = self.trail.bounds.get(idx).copied() else {
            return Err(solver::LpError::UnknownVar(var));
        };
        let Some(meta) = self.engine.cols.get(idx).copied() else {
            return Err(solver::LpError::UnknownVar(var));
        };
        if !domain::Bounds::admits(i128::from(value)) {
            return Err(solver::LpError::Domain(
                domain::DomainError::BoundOutOfRange { value },
            ));
        }

        let new_bounds = match side {
            solver::Side::Lower => {
                if let Some(lo) = cur.0.finite() {
                    if value < lo {
                        return Err(solver::LpError::WidensBound);
                    }
                    if value == lo {
                        return Ok(solver::Tightened::Unchanged);
                    }
                }
                if cur.1.finite().is_some_and(|hi| value > hi) {
                    return Ok(solver::Tightened::Empty);
                }
                (domain::Endpoint::Finite(value), cur.1)
            }
            solver::Side::Upper => {
                if let Some(hi) = cur.1.finite() {
                    if value > hi {
                        return Err(solver::LpError::WidensBound);
                    }
                    if value == hi {
                        return Ok(solver::Tightened::Unchanged);
                    }
                }
                if cur.0.finite().is_some_and(|lo| value < lo) {
                    return Ok(solver::Tightened::Empty);
                }
                (cur.0, domain::Endpoint::Finite(value))
            }
        };

        let active = self
            .engine
            .simplex
            .bounds(simplex_bound::Target::Column(meta.id))
            .ok_or_else(|| {
                solver::LpError::Invariant(core_invariant::Error::new(
                    &"milp_lp::solver::tighten_box",
                ))
            })?;
        let fits_warm = match side {
            solver::Side::Lower => {
                value > active.lower()
                    && value <= active.upper()
                    && !(meta.initially_free_upper.is_free() && value == active.upper())
            }
            solver::Side::Upper => {
                value < active.upper()
                    && value >= active.lower()
                    && !(meta.initially_free_lower.is_free() && value == active.lower())
            }
        };

        if fits_warm {
            let s = match side {
                solver::Side::Lower => simplex_bound::Side::Lower,
                solver::Side::Upper => simplex_bound::Side::Upper,
            };
            let _ = self
                .engine
                .simplex
                .tighten(meta.id, s, value)
                .map_err(|err| match err {
                    simplex_bound::Error::UnknownColumn(_) => solver::LpError::UnknownVar(var),
                    simplex_bound::Error::Widens { .. } => solver::LpError::WidensBound,
                    _ => solver::LpError::Invariant(core_invariant::Error::new(
                        &"milp_lp::solver::tighten",
                    )),
                })?;
        } else {
            let mut next_bounds = self.trail.bounds.clone();
            if let Some(slot) = next_bounds.get_mut(idx) {
                *slot = new_bounds;
            }
            let pending_rows = self.engine.pending_rows();
            let (rebuilt_engine, rebuilt_cols, rebuilt_rows) = rebuild::build_engine_from_state(
                &next_bounds,
                &pending_rows,
                &self.objective.costs_min,
                value.saturating_abs(),
                self.config.options,
            )?;
            self.engine
                .replace(rebuilt_engine, rebuilt_cols, rebuilt_rows);
        }

        self.trail.record_tighten(idx, cur, new_bounds);

        Ok(solver::Tightened::Applied)
    }

    /// Tightens the lower bound of `var` to `lower` (`x >= lower`).
    pub fn tighten_lower(
        &mut self,
        var: solver::Var,
        lower: i64,
    ) -> Result<solver::Tightened, solver::LpError> {
        self.tighten(var, solver::Side::Lower, lower)
    }

    /// Tightens the upper bound of `var` to `upper` (`x <= upper`).
    pub fn tighten_upper(
        &mut self,
        var: solver::Var,
        upper: i64,
    ) -> Result<solver::Tightened, solver::LpError> {
        self.tighten(var, solver::Side::Upper, upper)
    }

    /// Appends a permanent constraint row warm-started from the current basis.
    pub fn add_row(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, i64)>,
        range: domain::Range,
    ) -> Result<solver::Row, solver::LpError> {
        let summed = builder::sum_lp_terms(self.engine.cols.len(), terms)?;
        if summed.is_empty() {
            return Err(solver::LpError::EmptyRow);
        }
        let engine_range = row_scale::domain_range_to_simplex(range)?;
        let pairs: Vec<(simplex_column::Id, i64)> = summed
            .iter()
            .map(|&(slot, coeff)| {
                usize::try_from(slot)
                    .ok()
                    .and_then(|i| self.engine.cols.get(i))
                    .map(|meta| (meta.id, coeff))
                    .ok_or(solver::LpError::UnknownVar(solver::Var::from_slot(slot)))
            })
            .collect::<Result<_, _>>()?;
        let simplex_terms =
            simplex_term::Terms::from_values(pairs).map_err(|_| solver::LpError::Overflow)?;
        let slot =
            u32::try_from(self.engine.rows.len()).map_err(|_| solver::LpError::TooManyItems {
                kind: "constraints",
            })?;
        let has_free_var = summed.iter().any(|&(c, _)| {
            usize::try_from(c)
                .ok()
                .and_then(|i| self.trail.bounds.get(i))
                .is_some_and(|b| b.0.is_free() || b.1.is_free())
        });
        if has_free_var && self.row_exceeds_engine_box(&summed, engine_range) {
            self.rebuild_with_appended_row(summed, engine_range)?;
            return Ok(solver::Row::from_slot(slot));
        }

        match self.engine.simplex.append_row(simplex_terms, engine_range) {
            Ok(id) => {
                self.engine.rows.push(direct::RowMeta {
                    id,
                    terms: summed,
                    range: engine_range,
                });
                Ok(solver::Row::from_slot(slot))
            }
            Err(simplex_cut::Error::UnreachableRange { .. }) if has_free_var => {
                self.rebuild_with_appended_row(summed, engine_range)?;
                Ok(solver::Row::from_slot(slot))
            }
            Err(err) => Err(match err {
                simplex_cut::Error::UnreachableRange { .. } => solver::LpError::UnreachableRow,
                simplex_cut::Error::UnknownColumn(c) => {
                    solver::LpError::UnknownVar(solver::Var::from_slot(c.get()))
                }
                simplex_cut::Error::RowNotRepresentable { .. } => solver::LpError::Overflow,
                simplex_cut::Error::TooMany { .. } => solver::LpError::TooManyItems {
                    kind: "constraints",
                },
                simplex_cut::Error::Invariant(_) => solver::LpError::Invariant(
                    core_invariant::Error::new(&"milp_lp::solver::add_row"),
                ),
                _ => solver::LpError::Overflow,
            }),
        }
    }

    /// Appends `sum(a_i * x_i) <= rhs` warm-started from the current basis.
    pub fn add_le(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, i64)>,
        rhs: i64,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_row(terms, domain::Range::AtMost(rhs))
    }

    /// Appends `sum(a_i * x_i) >= rhs` warm-started from the current basis.
    pub fn add_ge(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, i64)>,
        rhs: i64,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_row(terms, domain::Range::AtLeast(rhs))
    }

    /// Appends `sum(a_i * x_i) == rhs` warm-started from the current basis.
    pub fn add_eq(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, i64)>,
        rhs: i64,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_row(terms, domain::Range::Equal(rhs))
    }

    /// Appends `sum(a_i * x_i) <= rhs` over exact [`number::Rational`] values.
    pub fn add_le_rational(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, number::Rational)>,
        rhs: number::Rational,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_scaled_rational_row(terms, None, Some(rhs))
    }

    /// Appends `sum(a_i * x_i) >= rhs` over exact [`number::Rational`] values.
    pub fn add_ge_rational(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, number::Rational)>,
        rhs: number::Rational,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_scaled_rational_row(terms, Some(rhs), None)
    }

    /// Appends `sum(a_i * x_i) == rhs` over exact [`number::Rational`] values.
    pub fn add_eq_rational(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, number::Rational)>,
        rhs: number::Rational,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_scaled_rational_row(terms, Some(rhs.clone()), Some(rhs))
    }

    fn add_scaled_rational_row(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, number::Rational)>,
        lower: Option<number::Rational>,
        upper: Option<number::Rational>,
    ) -> Result<solver::Row, solver::LpError> {
        let scaled =
            row_scale::scale_var_rational_row(self.engine.cols.len(), terms, lower, upper)?;
        let range = builder::scaled_bounds_to_range(scaled.lower, scaled.upper)?;

        self.add_row(scaled.terms, range)
    }
}
