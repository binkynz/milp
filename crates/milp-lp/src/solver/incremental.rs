//! Incremental bound tightening, row appending, undo trail, and warm-start basis operations on
//! [`solver::LpSolver`].

use milp_core::{domain, invariant as core_invariant, raw};
use milp_exact::number;
use milp_simplex::{
    bound as simplex_bound, column as simplex_column, cut as simplex_cut, term as simplex_term,
};

use crate::solver::{builder, direct, rebuild, row_scale};
use crate::{basis, solver};

impl solver::LpSolver {
    /// Returns the number of structural variables in this LP.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.cols.len()
    }

    /// Returns the number of constraint rows currently in this LP.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.rows.len()
    }

    /// Returns the [`solver::Var`] handle for zero-based variable slot `index`, or `None` if out
    /// of range.
    #[must_use]
    pub fn var(&self, index: usize) -> Option<solver::Var> {
        (index < self.cols.len())
            .then(|| u32::try_from(index).ok().map(solver::Var::from_slot))
            .flatten()
    }

    /// Returns the [`solver::Row`] handle for zero-based row slot `index`, or `None` if out of
    /// range.
    #[must_use]
    pub fn row(&self, index: usize) -> Option<solver::Row> {
        (index < self.rows.len())
            .then(|| u32::try_from(index).ok().map(solver::Row::from_slot))
            .flatten()
    }

    /// Returns the active [`solver::LpOptions`].
    #[must_use]
    pub const fn options(&self) -> solver::LpOptions {
        self.options
    }

    /// Returns total dual simplex pivots performed across all solves on this solver.
    #[must_use]
    pub fn pivots(&self) -> u64 {
        self.pivots_offset
            .saturating_add(self.engine.counters().pivots)
    }

    /// Returns the currently active `(lower, upper)` endpoints of `var`, or `None` if unknown.
    #[must_use]
    pub fn bounds(&self, var: solver::Var) -> Option<(domain::Endpoint, domain::Endpoint)> {
        self.user_bounds.get(var.index()).copied()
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
        basis::BasisSnapshot::from_simplex(self.engine.basis(retention.to_simplex()))
    }

    /// Restores a previously captured [`basis::BasisSnapshot`] for warm-starting.
    pub fn load_basis(&mut self, snapshot: &basis::BasisSnapshot) -> Result<(), solver::LpError> {
        self.engine
            .load(snapshot.as_simplex())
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
        let meta = self.cols.get(var.index())?;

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
        let meta = self.rows.get(row.index())?;

        snapshot.row_status(meta.id)
    }

    /// Captures an opaque snapshot of the adaptive simplex crossover selectors.
    #[must_use]
    pub fn crossover_snapshot(&self) -> basis::CrossoverSnapshot {
        basis::CrossoverSnapshot::from_simplex(self.engine.crossover_snapshot())
    }

    /// Restores adaptive simplex crossover selectors from `snapshot`.
    pub fn restore_crossover(&mut self, snapshot: &basis::CrossoverSnapshot) {
        self.engine.restore_crossover(snapshot.as_simplex());
    }

    /// Captures an undo-trail [`solver::Mark`] for subsequent bound tightenings.
    #[must_use]
    pub fn mark(&self) -> solver::Mark {
        solver::Mark {
            solver_id: self.solver_id,
            top_stamp: self.user_trail.last().map_or(0, |e| e.stamp),
            top_len: self.user_trail.len(),
            engine_mark: self.engine.mark(),
            engine_gen: self.engine_gen,
        }
    }

    /// Unwinds all trailed bound tightenings made since `mark` while keeping the basis warm.
    pub fn undo(&mut self, mark: solver::Mark) -> Result<(), solver::LpError> {
        if mark.solver_id != self.solver_id || mark.top_len > self.user_trail.len() {
            return Err(solver::LpError::StaleMark);
        }
        let stamp_matches = match mark.top_len {
            0 => mark.top_stamp == 0,
            len => self
                .user_trail
                .get(len.saturating_sub(1))
                .is_some_and(|e| e.stamp == mark.top_stamp),
        };
        if !stamp_matches {
            return Err(solver::LpError::StaleMark);
        }

        if mark.engine_gen == self.engine_gen {
            self.engine
                .undo(mark.engine_mark)
                .map_err(|_| solver::LpError::StaleMark)?;
            while self.user_trail.len() > mark.top_len {
                if let Some(entry) = self.user_trail.pop()
                    && let Some(slot) = self.user_bounds.get_mut(entry.slot)
                {
                    *slot = entry.prev;
                }
            }
            return Ok(());
        }

        let mut restored = self.user_bounds.clone();
        for entry in self.user_trail.iter().skip(mark.top_len).rev() {
            if let Some(slot) = restored.get_mut(entry.slot) {
                *slot = entry.prev;
            }
        }
        let pending_rows = self.pending_rows();
        let (rebuilt_engine, rebuilt_cols, rebuilt_rows) = rebuild::build_engine_from_state(
            &restored,
            &pending_rows,
            &self.costs_min,
            0,
            self.options,
        )?;
        self.user_trail.truncate(mark.top_len);
        self.user_bounds = restored;
        self.replace_engine(rebuilt_engine, rebuilt_cols, rebuilt_rows);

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
        let Some(cur) = self.user_bounds.get(idx).copied() else {
            return Err(solver::LpError::UnknownVar(var));
        };
        let Some(meta) = self.cols.get(idx).copied() else {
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
                    && !(meta.initially_free_upper && value == active.upper())
            }
            solver::Side::Upper => {
                value < active.upper()
                    && value >= active.lower()
                    && !(meta.initially_free_lower && value == active.lower())
            }
        };

        if fits_warm {
            let s = match side {
                solver::Side::Lower => simplex_bound::Side::Lower,
                solver::Side::Upper => simplex_bound::Side::Upper,
            };
            let _ = self
                .engine
                .tighten(meta.id, s, value)
                .map_err(|err| match err {
                    simplex_bound::Error::UnknownColumn(_) => solver::LpError::UnknownVar(var),
                    simplex_bound::Error::Widens { .. } => solver::LpError::WidensBound,
                    _ => solver::LpError::Invariant(core_invariant::Error::new(
                        &"milp_lp::solver::tighten",
                    )),
                })?;
        } else {
            let mut next_bounds = self.user_bounds.clone();
            if let Some(slot) = next_bounds.get_mut(idx) {
                *slot = new_bounds;
            }
            let pending_rows = self.pending_rows();
            let (rebuilt_engine, rebuilt_cols, rebuilt_rows) = rebuild::build_engine_from_state(
                &next_bounds,
                &pending_rows,
                &self.costs_min,
                value.saturating_abs(),
                self.options,
            )?;
            self.replace_engine(rebuilt_engine, rebuilt_cols, rebuilt_rows);
        }

        let stamp = self.next_stamp;
        self.next_stamp = self.next_stamp.saturating_add(1);
        self.user_trail.push(rebuild::UserTrailEntry {
            stamp,
            slot: idx,
            prev: cur,
        });
        if let Some(slot) = self.user_bounds.get_mut(idx) {
            *slot = new_bounds;
        }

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
        let summed = builder::sum_lp_terms(self.cols.len(), terms)?;
        if summed.is_empty() {
            return Err(solver::LpError::EmptyRow);
        }
        let engine_range = row_scale::domain_range_to_simplex(range)?;
        let pairs: Vec<(simplex_column::Id, i64)> = summed
            .iter()
            .map(|&(slot, coeff)| {
                usize::try_from(slot)
                    .ok()
                    .and_then(|i| self.cols.get(i))
                    .map(|meta| (meta.id, coeff))
                    .ok_or(solver::LpError::UnknownVar(solver::Var::from_slot(slot)))
            })
            .collect::<Result<_, _>>()?;
        let simplex_terms =
            simplex_term::Terms::from_values(pairs).map_err(|_| solver::LpError::Overflow)?;
        let slot = u32::try_from(self.rows.len()).map_err(|_| solver::LpError::TooManyItems {
            kind: "constraints",
        })?;
        let has_free_var = summed.iter().any(|&(c, _)| {
            usize::try_from(c)
                .ok()
                .and_then(|i| self.user_bounds.get(i))
                .is_some_and(|b| b.0.is_free() || b.1.is_free())
        });
        if has_free_var && self.row_exceeds_engine_box(&summed, engine_range) {
            self.rebuild_with_appended_row(summed, engine_range)?;
            return Ok(solver::Row::from_slot(slot));
        }

        match self.engine.append_row(simplex_terms, engine_range) {
            Ok(id) => {
                self.rows.push(direct::RowMeta {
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
        let scaled = row_scale::scale_var_rational_row(self.cols.len(), terms, lower, upper)?;
        let range = builder::scaled_bounds_to_range(scaled.lower, scaled.upper)?;

        self.add_row(scaled.terms, range)
    }
}
