//! Trailed bound tightening, relaxation, and objective switching with dual warm-start repair.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - Christian Schulte (1999). Comparing trailing and copying for constraint programming. In Proc. ICLP '99, MIT Press, pp. 275-289.

use crate::basis as shared_basis;
use crate::model::{self, column, objective, row, term};
use crate::policy;
use crate::session::{self, driver, trail};
use crate::{bound, slot};

impl session::Session {
    /// Returns the currently active finite [`column::Bounds`] of `target`, or `None` if `target`
    /// is out of range.
    pub fn bounds(&self, target: bound::Target) -> Option<column::Bounds> {
        let var = self.var(target).ok()?;

        self.state.domain().bounds(var).ok()
    }

    /// Returns the number of entries currently recorded on the undo trail.
    #[must_use]
    pub fn trail_len(&self) -> usize {
        self.history.trail.len()
    }

    /// Captures a copyable [`trail::Mark`] at the current position of the undo trail.
    pub fn mark(&self) -> trail::Mark {
        self.history.trail.mark()
    }

    /// Returns the engine's current row-set [`row::Version`].
    pub fn version(&self) -> row::Version {
        self.history.version
    }

    /// Tightens one side of a structural `column`'s box in place and records the change on the
    /// undo trail.
    ///
    /// Returns [`bound::Tightened::Empty`] without modifying the engine if `value` crosses the
    /// opposite bound. Fails with [`bound::Error::UnknownColumn`] if `column` is unknown or
    /// [`bound::Error::Widens`] if `value` would widen the current bound.
    pub fn tighten(
        &mut self,
        column: column::Id,
        side: bound::Side,
        value: i64,
    ) -> Result<bound::Tightened, bound::Error> {
        self.narrow(bound::Target::Column(column), side, value)
    }

    /// Restricts one side of a constraint `row`'s range in place and records the change on the
    /// undo trail.
    ///
    /// Commonly used to hold a completed lexicographic objective level at its proven bound.
    /// Fails with [`bound::Error::UnknownRow`], [`bound::Error::Deactivated`], or
    /// [`bound::Error::Widens`].
    pub fn restrict(
        &mut self,
        row: row::Id,
        side: bound::Side,
        value: i64,
    ) -> Result<bound::Tightened, bound::Error> {
        self.narrow(bound::Target::Row(row), side, value)
    }

    /// Relaxes one side of a column box or row range back toward (and never beyond) the model's
    /// built bound, recording the change on the undo trail.
    ///
    /// Fails with [`bound::Error::UnknownColumn`], [`bound::Error::UnknownRow`],
    /// [`bound::Error::Deactivated`], [`bound::Error::Narrows`], or
    /// [`bound::Error::BeyondModel`].
    pub fn relax(
        &mut self,
        target: bound::Target,
        side: bound::Side,
        value: i64,
    ) -> Result<bound::Relaxed, bound::Error> {
        let var = self.open(target)?;
        let model = self.model().bounds(var).ok_or(session::InvariantError {
            at: "engine::relax",
        })?;
        let current = self.state.domain().bounds(var)?;

        match column::relax_bounds(current, side, value, model)? {
            Some(next) => {
                self.change(var, current, next)?;
                Ok(bound::Relaxed::Applied)
            }
            None => Ok(bound::Relaxed::Unchanged),
        }
    }

    /// Switches the active minimization objective in place while keeping the current basis,
    /// recording the change on the undo trail.
    ///
    /// Re-activating the already active objective is a no-op that preserves optimal views and
    /// pushes no trail entry. Fails with [`objective::Error::Unknown`] if `objective` is out of
    /// range.
    pub fn activate(&mut self, objective: objective::Id) -> Result<(), objective::Error> {
        if objective.get() >= self.model().objectives() {
            return Err(objective::Error::Unknown(objective));
        }

        let previous = self.state.costs().objective();
        if objective == previous {
            return Ok(());
        }

        self.adopt(objective)?;
        self.history
            .trail
            .push(trail::Entry::Objective { previous });
        Ok(())
    }

    /// Replaces the active objective's coefficients in place while keeping the current basis,
    /// LU factorization, and steepest-edge weights warm.
    ///
    /// Not trailed; advances [`Session::version`](session::Session::version) and invalidates any
    /// held hot start or prior proof bindings. Fails without mutating state if any column in
    /// `terms` does not belong to the model.
    pub fn replace_objective(&mut self, terms: term::Terms) -> Result<(), objective::Error> {
        let obj_id = self.state.costs().objective();
        let ncols = self.spec.problem.model().columns();
        let mut entries = Vec::with_capacity(terms.len());
        for (col, coeff) in terms.iter() {
            if col.get() >= ncols {
                return Err(objective::Error::UnknownColumn(col));
            }
            entries.push((slot::Var::from(col), coeff.get()));
        }
        let entries = model::Entries::new(entries);

        let was_optimal = self.is_optimal();
        self.history.continuation = driver::Continuation::Fresh;
        self.conclude(shared_basis::Optimum::Lost);
        self.history.hot.forget();
        self.proofs.proof.forget(&mut self.stats.counters);
        self.history.version = self.history.version.following();

        if !self.spec.problem.replace_objective(obj_id, entries)
            || !self.state.activate(
                self.spec.problem.model(),
                self.spec.problem.scaling(),
                obj_id,
            )
        {
            return Err(objective::Error::Unknown(obj_id));
        }
        let keep_primal_feasibility = matches!(
            self.spec.settings.method,
            policy::Method::Primal | policy::Method::Sifting
        ) || (self.spec.settings.method == policy::Method::Auto
            && self.spec.settings.warm_method == policy::WarmMethod::Strict
            && was_optimal);
        if keep_primal_feasibility {
            self.basis.distrust();
            if self.basis.inverse().status() == shared_basis::inverse::Status::Factored {
                let _ = self
                    .basis
                    .recompute_duals(&mut self.state, self.spec.problem.scaling())?;
            }
        } else {
            self.engines.dual_mut().reprice(
                &mut self.basis,
                &mut self.state,
                self.spec.problem.scaling(),
            )?;
        }
        self.engines
            .invalidate_non_dual(self.spec.problem.scaling());
        self.tally();
        Ok(())
    }

    /// Unwinds every trailed bound, range, and objective change made since `mark` while keeping
    /// the current basis for warm re-solving.
    ///
    /// Fails with [`trail::Error::Stale`] or [`trail::Error::Foreign`] if `mark` is invalid.
    pub fn undo(&mut self, mark: trail::Mark) -> Result<(), trail::Error> {
        self.conclude(shared_basis::Optimum::Lost);
        if !self.history.trail.at(mark) {
            self.history.continuation = driver::Continuation::Fresh;
        }
        let method = self.spec.settings.method;
        let (problem, state, basis, engines) = (
            &self.spec.problem,
            &mut self.state,
            &mut self.basis,
            &mut self.engines,
        );

        self.history.trail.unwind(mark, |entry| match entry {
            trail::Entry::Box { var, previous } => {
                state.unwind_box(var, previous, problem.scaling())
            }
            trail::Entry::Objective { previous } => {
                if !state.activate(problem.model(), problem.scaling(), previous) {
                    return Err(super::InvariantError {
                        at: "engine::undo objective",
                    });
                }
                if matches!(method, policy::Method::Primal | policy::Method::Sifting) {
                    basis.distrust();
                    if basis.inverse().status() == shared_basis::inverse::Status::Factored {
                        let _ = basis.recompute_duals(state, problem.scaling())?;
                    }
                    Ok(())
                } else {
                    engines.dual_mut().reprice(basis, state, problem.scaling())
                }
            }
        })?;
        engines.invalidate_non_dual(problem.scaling());
        self.tally();
        Ok(())
    }

    /// Updates the perturbation [`policy::Raise`] rule for subsequent solves and any
    /// engines rebuilt from this one.
    ///
    /// Setting the already-active rule is a no-op; changing it resets any budget-stopped
    /// continuation to fresh.
    pub fn set_raise(&mut self, raise: policy::Raise) {
        if self.spec.settings.perturbation.raise == raise {
            return;
        }

        self.spec.settings = policy::SimplexPolicy {
            perturbation: policy::PerturbationPolicy {
                raise,
                ..self.spec.settings.perturbation
            },
            ..self.spec.settings
        };
        self.engines.dual_mut().set_raise(raise);
        self.history.continuation = driver::Continuation::Fresh;
    }

    fn var(&self, target: bound::Target) -> Result<slot::Var, bound::Error> {
        target.var(self.spec.problem.model(), self.spec.problem.scaling())
    }

    // A box that may change: a deactivated row's range stays as it is until it is reactivated.
    fn open(&self, target: bound::Target) -> Result<slot::Var, bound::Error> {
        let var = self.var(target)?;

        match target {
            bound::Target::Row(row) if self.state.rows().saved(var).is_some() => {
                Err(bound::Error::Deactivated(row))
            }
            _ => Ok(var),
        }
    }

    fn narrow(
        &mut self,
        target: bound::Target,
        side: bound::Side,
        value: i64,
    ) -> Result<bound::Tightened, bound::Error> {
        let var = self.open(target)?;
        let current = self.state.domain().bounds(var)?;

        Ok(match column::tighten_bounds(current, side, value)? {
            bound::Tightening::Narrowed(next) => {
                self.change(var, current, next)?;
                bound::Tightened::Applied
            }
            bound::Tightening::Unchanged => bound::Tightened::Unchanged,
            bound::Tightening::Empty => bound::Tightened::Empty,
        })
    }

    fn change(
        &mut self,
        var: slot::Var,
        previous: column::Bounds,
        next: column::Bounds,
    ) -> Result<(), bound::Error> {
        self.history.continuation = driver::Continuation::Fresh;
        self.conclude(shared_basis::Optimum::Lost);
        self.state
            .placement()
            .reshape(var, next, self.spec.problem.scaling())?;
        self.history.trail.push(trail::Entry::Box { var, previous });
        Ok(())
    }

    // The new objective's costs, with y and d recomputed and every nonbasic moved to the side
    // its d_j selects (unless keeping primal feasibility for Primal / Auto).
    fn adopt(&mut self, objective: objective::Id) -> Result<(), objective::Error> {
        let was_optimal = self.is_optimal();
        self.history.continuation = driver::Continuation::Fresh;
        self.conclude(shared_basis::Optimum::Lost);
        if !self.state.activate(
            self.spec.problem.model(),
            self.spec.problem.scaling(),
            objective,
        ) {
            return Err(objective::Error::Unknown(objective));
        }

        let keep_primal_feasibility = matches!(
            self.spec.settings.method,
            policy::Method::Primal | policy::Method::Sifting
        ) || (self.spec.settings.method == policy::Method::Auto
            && self.spec.settings.warm_method == policy::WarmMethod::Strict
            && was_optimal);
        if keep_primal_feasibility {
            self.basis.distrust();
            if self.basis.inverse().status() == shared_basis::inverse::Status::Factored {
                let _ = self
                    .basis
                    .recompute_duals(&mut self.state, self.spec.problem.scaling())?;
            }
        } else {
            self.engines.dual_mut().reprice(
                &mut self.basis,
                &mut self.state,
                self.spec.problem.scaling(),
            )?;
        }
        self.engines
            .invalidate_non_dual(self.spec.problem.scaling());
        self.tally();
        Ok(())
    }
}
