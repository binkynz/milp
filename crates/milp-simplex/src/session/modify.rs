//! Trailed bound tightening, relaxation, and objective switching with dual warm-start repair.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - Christian Schulte (1999). Comparing trailing and copying for constraint programming. In Proc. ICLP '99, MIT Press, pp. 275-289.

use std::sync::Arc;

use milp_core::clock;

use crate::basis as shared_basis;
use crate::bound::proof;
use crate::model::{self, column, objective, row, term};
use crate::session::{self, driver, engine, snapshot, trail};
use crate::{bound, policy, slot, state};

impl session::Session {
    /// Returns the currently active finite [`column::Bounds`] of `target`, or `None` if `target`
    /// is out of range.
    pub fn bounds(&self, target: bound::Target) -> Option<column::Bounds> {
        let var = self.var(target).ok()?;

        self.state.domain().bounds(var).ok()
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

    /// Refines basic primal values `x_B` in place on the current factored basis via compensated
    /// residual FTRAN steps, recording touched linear-algebra operations onto `clock`.
    pub fn refine_primals_with_clock(
        &mut self,
        clock: &mut clock::DetClock,
    ) -> Result<bool, session::InvariantError> {
        if self.basis.inverse().status() != shared_basis::inverse::Status::Factored {
            return Ok(false);
        }
        self.basis
            .refine_primals(self.spec.problem.scaling(), &mut self.state)?;
        self.engines.dual_mut().invalidate_pricing();
        let touched = self.basis.take_touched();
        let ops = touched.solves().saturating_add(touched.passes.recomputed);
        if ops > 0 {
            clock.record(clock::CounterFamily::Engine, ops);
        }
        self.stats.counters.touched.absorb(touched);
        Ok(true)
    }

    /// Applies one [`policy::Polish`] rung onto this session in place, keeping the live basis,
    /// LU factorization, and steepest-edge weights warm whenever scaling and start mode permit.
    pub fn apply_polish_step(
        &mut self,
        polish: policy::Polish,
        base: policy::SimplexPolicy,
    ) -> Result<(), session::InvariantError> {
        let next = polish.apply(base);
        let scaling_changed = next.scaling.mode != self.spec.problem.mode;
        let cold = polish.start() == policy::PolishStart::Cold;

        if !cold && !scaling_changed {
            self.spec.settings = next;
            self.basis.set_tolerances(next);
            self.engines
                .dual_mut()
                .set_perturbation(next.perturbation.mode);
            if self.state.costs().altered() && next.perturbation.mode == policy::Perturbation::Off {
                self.state.restore_costs();
            }
            self.engines.dual_mut().invalidate_pricing();
            self.basis.distrust();
            self.history.continuation = driver::Continuation::Fresh;
            self.conclude(shared_basis::Optimum::Lost);
            return Ok(());
        }

        let warm_snap = (!cold).then(|| self.basis(snapshot::Weights::Keep));
        if scaling_changed {
            let model = Arc::clone(&self.spec.problem.model);
            self.spec.problem =
                session::Problem::new(model, next.scaling.mode, next.scaling.equilibration);
        }
        self.spec.settings = next;
        let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());
        let mut renewed = state::State::renewed(model, scaling, &self.state)?;
        if next.method == policy::Method::Primal {
            renewed.reposition_for_primal_cold(model);
        }
        self.proofs.proof.forget(&mut self.stats.counters);
        let path = self.stats.diagnostics.trace.path;
        self.stats.diagnostics.absorb(&self.proofs.proof.tallied());
        self.stats.diagnostics.trace.path = path;
        self.state = renewed;
        self.basis = shared_basis::Basis::new(scaling, next);
        self.engines = engine::EngineBank::new(scaling, next);
        self.proofs.proof = proof::Proof::new(model.rows(), model.columns());
        self.history.hot.forget();
        self.history.continuation = driver::Continuation::Fresh;
        self.conclude(shared_basis::Optimum::Lost);
        if let Some(snap) = warm_snap {
            let _ = self.load(&snap);
        }
        Ok(())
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
