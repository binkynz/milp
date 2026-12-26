//! Trailed bound tightening, relaxation, and objective switching with dual warm-start repair.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - Christian Schulte (1999). Comparing trailing and copying for constraint programming. In Proc. ICLP '99, MIT Press, pp. 275-289.

mod method;
mod reconfigure;

pub use method::MethodGuard;

use crate::basis as shared_basis;
use crate::model::{self, column, objective, row, term};
use crate::session::{self, driver, engine, snapshot, trail};
use crate::{bound, policy, scale, slot};

/// Saved pre-polish policy, problem scaling, and initial basis snapshot captured by
/// [`session::Session::begin_polish`].
#[must_use]
#[derive(Debug)]
pub struct PolishBackup {
    base_policy: policy::SimplexPolicy,
    saved_scaling: Option<(policy::Scaling, scale::Scaling)>,
    init_snap: snapshot::Snapshot,
    origin: Origin,
}

// What reached the vertex a polish works on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin {
    Simplex,
    // If strict tolerances do not mend it, the simplex solves on its own before anything else.
    Barrier,
    // The simplex is solving on its own; its optimum is the one to polish from then on.
    Restarted,
}

/// Whether [`session::Session::apply_polish_step`] runs from the current live basis or reloads
/// the pre-polish snapshot saved in [`PolishBackup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolishBasisSource {
    /// Keep the current live basis (used on the initial polish rung).
    Live,
    /// Reload the pre-polish snapshot saved in [`PolishBackup`] after a prior rung failed. If a
    /// barrier reached that vertex, the simplex solves from scratch under the pre-polish policy in
    /// place of the first such rung, and the later ones polish its optimum.
    RestoreInitial,
}

impl session::Session {
    /// Returns the currently active finite [`column::Bounds`] of `target`, or `None` if `target`
    /// is out of range.
    pub fn bounds(&self, target: bound::Target) -> Option<column::Bounds> {
        let var = self.var(target).ok()?;

        self.body.state.domain().bounds(var).ok()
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
            at: &"engine::relax",
        })?;
        let current = self.body.state.domain().bounds(var)?;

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

        let previous = self.body.state.costs().objective();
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
        let obj_id = self.body.state.costs().objective();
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
        self.proofs.root.clear();
        self.history.version = self.history.version.following();

        let body = &mut *self.body;
        if !self.spec.problem.replace_objective(obj_id, entries)
            || !body
                .state
                .activate(self.spec.problem.model(), &body.scaling, obj_id)
        {
            return Err(objective::Error::Unknown(obj_id));
        }
        let keep_primal_feasibility = matches!(
            self.spec.settings.dispatch.method,
            policy::Method::Primal | policy::Method::Sifting
        ) || (self.spec.settings.dispatch.method
            == policy::Method::Auto
            && self.spec.settings.dispatch.warm_method == policy::WarmMethod::Strict
            && was_optimal);
        let basis_factored =
            self.body.basis.inverse().status() == shared_basis::inverse::Status::Factored;
        if keep_primal_feasibility {
            self.body.basis.distrust();
            if basis_factored {
                self.body.recompute_duals()?;
            }
        } else {
            self.body.reprice()?;
        }
        let primal_preserved = keep_primal_feasibility
            && basis_factored
            && self.last_engine == super::ActiveEngine::Primal;
        let body = &mut *self.body;
        body.engines
            .apply_change(engine::StateChange::ObjectiveReplaced {
                scaling: &body.scaling,
                primal_preserved,
            });
        self.tally();
        Ok(())
    }

    /// Unwinds every trailed bound, range, and objective change made since `mark` while keeping
    /// the current basis for warm re-solving.
    ///
    /// Fails with [`trail::Error::Stale`] or [`trail::Error::Foreign`] if `mark` is invalid.
    pub fn undo(&mut self, mark: trail::Mark) -> Result<(), trail::Error> {
        self.history.trail.validate(mark)?;
        if self.history.trail.at(mark) {
            // Nothing to unwind: a solve that stopped on its budget goes on, so its engine keeps
            // the stage that concluding would drop.
            if self.history.continuation == driver::Continuation::Continuing {
                self.history.optimum = shared_basis::Optimum::Lost;
                return Ok(());
            }
        } else {
            self.history.continuation = driver::Continuation::Fresh;
        }
        self.conclude(shared_basis::Optimum::Lost);
        let method = self.spec.settings.dispatch.method;
        let (problem, body) = (&self.spec.problem, &mut *self.body);

        self.history.trail.unwind(mark, |entry| match entry {
            trail::Entry::Box { var, previous } => {
                body.state.unwind_box(var, previous, &body.scaling)
            }
            trail::Entry::Objective { previous } => {
                if !body
                    .state
                    .activate(problem.model(), &body.scaling, previous)
                {
                    return Err(super::InvariantError {
                        at: &"engine::undo objective",
                    });
                }
                if matches!(method, policy::Method::Primal | policy::Method::Sifting) {
                    body.basis.distrust();
                    if body.basis.inverse().status() == shared_basis::inverse::Status::Factored {
                        body.recompute_duals()?;
                    }
                    Ok(())
                } else {
                    body.reprice()
                }
            }
        })?;
        body.engines
            .apply_change(engine::StateChange::BasisReplaced {
                scaling: &body.scaling,
            });
        self.tally();
        Ok(())
    }

    fn var(&self, target: bound::Target) -> Result<slot::Var, bound::Error> {
        target.var(self.spec.problem.model(), &self.body.scaling)
    }

    // A box that may change: a deactivated row's range stays as it is until it is reactivated.
    fn open(&self, target: bound::Target) -> Result<slot::Var, bound::Error> {
        let var = self.var(target)?;

        match target {
            bound::Target::Row(row) if self.body.state.rows().saved(var).is_some() => {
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
        let current = self.body.state.domain().bounds(var)?;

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
        let body = &mut *self.body;
        body.state.placement().reshape(var, next, &body.scaling)?;
        body.engines.apply_change(engine::StateChange::BoxChanged);
        self.history.trail.push(trail::Entry::Box { var, previous });
        Ok(())
    }

    // The new objective's costs, with y and d recomputed and every nonbasic moved to the side
    // its d_j selects (unless keeping primal feasibility for Primal / Auto).
    fn adopt(&mut self, objective: objective::Id) -> Result<(), objective::Error> {
        let was_optimal = self.is_optimal();
        self.history.continuation = driver::Continuation::Fresh;
        self.conclude(shared_basis::Optimum::Lost);
        let body = &mut *self.body;
        if !body
            .state
            .activate(self.spec.problem.model(), &body.scaling, objective)
        {
            return Err(objective::Error::Unknown(objective));
        }

        let keep_primal_feasibility = matches!(
            self.spec.settings.dispatch.method,
            policy::Method::Primal | policy::Method::Sifting
        ) || (self.spec.settings.dispatch.method
            == policy::Method::Auto
            && self.spec.settings.dispatch.warm_method == policy::WarmMethod::Strict
            && was_optimal);
        let basis_factored =
            self.body.basis.inverse().status() == shared_basis::inverse::Status::Factored;
        if keep_primal_feasibility {
            self.body.basis.distrust();
            if basis_factored {
                self.body.recompute_duals()?;
            }
        } else {
            self.body.reprice()?;
        }
        let primal_preserved = keep_primal_feasibility
            && basis_factored
            && self.last_engine == super::ActiveEngine::Primal;
        let body = &mut *self.body;
        body.engines
            .apply_change(engine::StateChange::ObjectiveReplaced {
                scaling: &body.scaling,
                primal_preserved,
            });
        self.tally();
        Ok(())
    }
}
