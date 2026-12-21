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

/// Saved pre-polish policy, problem scaling, and initial basis snapshot captured by
/// [`session::Session::begin_polish`].
#[must_use]
#[derive(Debug)]
pub struct PolishBackup {
    base_policy: policy::SimplexPolicy,
    saved_problem: Option<session::Problem>,
    init_snap: snapshot::Snapshot,
}

/// Whether [`session::Session::apply_polish_step`] runs from the current live basis or reloads
/// the pre-polish snapshot saved in [`PolishBackup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolishBasisSource {
    /// Keep the current live basis (used on the initial polish rung).
    Live,
    /// Reload the pre-polish snapshot saved in [`PolishBackup`] after a prior rung failed.
    RestoreInitial,
}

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
        self.proofs.root.clear();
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
            self.spec.settings.dispatch.method,
            policy::Method::Primal | policy::Method::Sifting
        ) || (self.spec.settings.dispatch.method
            == policy::Method::Auto
            && self.spec.settings.dispatch.warm_method == policy::WarmMethod::Strict
            && was_optimal);
        let basis_factored =
            self.basis.inverse().status() == shared_basis::inverse::Status::Factored;
        if keep_primal_feasibility {
            self.basis.distrust();
            if basis_factored {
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
        if keep_primal_feasibility
            && basis_factored
            && self.last_engine == super::ActiveEngine::Primal
        {
            self.engines
                .preserve_primal_for_objective_replace(self.spec.problem.scaling());
        } else {
            self.engines
                .invalidate_non_dual(self.spec.problem.scaling());
        }
        self.tally();
        Ok(())
    }

    /// Unwinds every trailed bound, range, and objective change made since `mark` while keeping
    /// the current basis for warm re-solving.
    ///
    /// Fails with [`trail::Error::Stale`] or [`trail::Error::Foreign`] if `mark` is invalid.
    pub fn undo(&mut self, mark: trail::Mark) -> Result<(), trail::Error> {
        self.history.trail.validate(mark)?;
        self.conclude(shared_basis::Optimum::Lost);
        if !self.history.trail.at(mark) {
            self.history.continuation = driver::Continuation::Fresh;
        }
        let method = self.spec.settings.dispatch.method;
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

    /// Updates the perturbation seed for subsequent solves on this session.
    ///
    /// Setting the already-active seed is a no-op; changing it resets any budget-stopped
    /// continuation to fresh.
    pub fn set_perturbation_seed(&mut self, seed: u64) {
        if self.spec.settings.perturbation.seed == seed {
            return;
        }
        self.spec.settings = policy::SimplexPolicy {
            perturbation: policy::PerturbationPolicy {
                seed,
                ..self.spec.settings.perturbation
            },
            ..self.spec.settings
        };
        self.basis.set_tolerances(self.spec.settings);
        if let Some(primal) = &mut self.engines.primal {
            primal.set_perturbation(self.spec.settings.perturbation);
        }
        self.history.hot.forget();
        self.history.continuation = driver::Continuation::Fresh;
    }

    /// Updates the matrix [`policy::Scaling`] mode for subsequent solves on this session.
    ///
    /// Setting the already-active scaling mode is a no-op. On a cold untouched session (zero
    /// solves, fresh continuation, unfactored basis), rebuilds with the configured crash basis;
    /// otherwise preserves active bounds, rows, and the current basis partition without weights.
    pub fn set_scaling(&mut self, mode: policy::Scaling) -> Result<(), snapshot::Error> {
        if self.spec.problem.mode == mode && self.spec.settings.scaling.mode == mode {
            return Ok(());
        }
        let next = policy::SimplexPolicy {
            scaling: policy::ScalingPolicy {
                mode,
                ..self.spec.settings.scaling
            },
            ..self.spec.settings
        };
        let cold = self.stats.counters.solves == 0
            && self.history.continuation == driver::Continuation::Fresh
            && self.basis.inverse().status() == shared_basis::inverse::Status::Unfactored;
        let saved_snap = (!cold).then(|| self.basis(snapshot::Weights::Drop));
        self.spec.problem = session::Problem::new(
            Arc::clone(&self.spec.problem.model),
            mode,
            next.scaling.equilibration,
        );
        let crash_mode = if cold {
            next.dispatch.crash
        } else {
            policy::Crash::Off
        };
        self.rebuild_polish_session(next, crash_mode, true)?;
        if let Some(snap) = saved_snap {
            self.load(&snap)?;
        }
        Ok(())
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
        self.flush_basis_touched_to_clock(clock);
        Ok(true)
    }

    fn flush_basis_touched_to_clock(&mut self, clock: &mut clock::DetClock) {
        let touched = self.basis.take_touched();
        let ops = touched.solves().saturating_add(touched.passes.recomputed);
        if ops > 0 {
            clock.record(clock::CounterFamily::Engine, ops);
        }
        self.stats.counters.touched.absorb(touched);
    }

    /// Captures the pre-polish policy and basis snapshot (with carried weights) before running
    /// [`policy::Polish::LADDER`].
    pub fn begin_polish(&self) -> PolishBackup {
        PolishBackup {
            base_policy: self.spec.settings,
            saved_problem: None,
            init_snap: self.basis(snapshot::Weights::Keep),
        }
    }

    /// Applies one [`policy::Polish`] rung onto this session in place, restoring `backup`'s
    /// pre-polish basis when `source == PolishBasisSource::RestoreInitial` and charging all
    /// setup/rebuild work via `owe_copied` onto the next solve.
    pub fn apply_polish_step(
        &mut self,
        polish: policy::Polish,
        backup: &mut PolishBackup,
        source: PolishBasisSource,
    ) -> Result<(), snapshot::Error> {
        let next = polish.apply(backup.base_policy);
        let scaling_changed = next.scaling.mode != self.spec.problem.mode;
        let cold = polish.start() == policy::PolishStart::Cold;

        if !cold && !scaling_changed {
            if source == PolishBasisSource::RestoreInitial {
                if self.state.costs().altered() {
                    self.state.restore_costs();
                }
                self.load(&backup.init_snap)?;
            } else if self.state.costs().altered()
                && next.perturbation.mode == policy::Perturbation::Off
            {
                self.state.restore_costs();
                self.engines.dual_mut().reprice(
                    &mut self.basis,
                    &mut self.state,
                    self.spec.problem.scaling(),
                )?;
                self.basis.distrust_for_load();
            } else {
                self.basis.distrust_for_load();
            }
            self.spec.settings = next;
            self.basis.set_tolerances(next);
            self.engines.apply_policy(self.spec.problem.scaling(), next);
            self.history.continuation = driver::Continuation::Fresh;
            self.conclude(shared_basis::Optimum::Lost);
            return Ok(());
        }

        let new_scaling_built = if scaling_changed {
            if backup
                .saved_problem
                .as_ref()
                .is_some_and(|p| p.mode == next.scaling.mode)
            {
                if let Some(orig) = backup.saved_problem.take() {
                    self.spec.problem = orig;
                }
                false
            } else {
                let next_problem = session::Problem::new(
                    Arc::clone(&self.spec.problem.model),
                    next.scaling.mode,
                    next.scaling.equilibration,
                );
                let prev = std::mem::replace(&mut self.spec.problem, next_problem);
                if backup.saved_problem.is_none() {
                    backup.saved_problem = Some(prev);
                }
                true
            }
        } else {
            false
        };

        let crash_mode = if cold {
            next.dispatch.crash
        } else {
            policy::Crash::Off
        };
        self.rebuild_polish_session(next, crash_mode, new_scaling_built)?;
        if !cold {
            if scaling_changed {
                self.load(&backup.init_snap.without_weights())?;
            } else {
                self.load(&backup.init_snap)?;
            }
        }
        Ok(())
    }

    /// Restores the pre-polish policy, problem scaling, and either `optimal_snap` (when polishing
    /// succeeded) or `backup`'s initial pre-polish basis (when all rungs failed), settling any
    /// rebuild copy debt onto `clock`.
    pub fn finish_polish(
        &mut self,
        mut backup: PolishBackup,
        optimal_snap: Option<&snapshot::Snapshot>,
        clock: &mut clock::DetClock,
    ) -> Result<(), snapshot::Error> {
        let base = backup.base_policy;
        if let Some(orig) = backup.saved_problem.take() {
            self.spec.problem = orig;
            self.rebuild_polish_session(base, policy::Crash::Off, false)?;
            match optimal_snap {
                Some(snap) => self.load(&snap.without_weights())?,
                None => self.load(&backup.init_snap)?,
            }
            self.settle_copies(clock);
            return Ok(());
        }

        let target_matches_live = optimal_snap.is_some_and(|snap| {
            self.basis.inverse().status() == shared_basis::inverse::Status::Factored
                && self.basis(snapshot::Weights::Drop).statuses_match(snap)
        });
        if optimal_snap.is_some() && target_matches_live {
            if self.state.costs().altered() {
                self.state.restore_costs();
                self.engines.dual_mut().reprice(
                    &mut self.basis,
                    &mut self.state,
                    self.spec.problem.scaling(),
                )?;
                self.flush_basis_touched_to_clock(clock);
            }
            self.spec.settings = base;
            self.basis.set_tolerances(base);
            self.engines.apply_policy(self.spec.problem.scaling(), base);
            self.basis.distrust_for_load();
            self.history.continuation = driver::Continuation::Fresh;
            self.conclude(shared_basis::Optimum::Lost);
            self.settle_copies(clock);
            return Ok(());
        }

        if self.state.costs().altered() {
            self.state.restore_costs();
        }
        self.spec.settings = base;
        self.basis.set_tolerances(base);
        self.engines.apply_policy(self.spec.problem.scaling(), base);
        self.load(optimal_snap.unwrap_or(&backup.init_snap))?;
        self.settle_copies(clock);
        Ok(())
    }

    fn rebuild_polish_session(
        &mut self,
        next: policy::SimplexPolicy,
        crash: policy::Crash,
        include_matrix_scan: bool,
    ) -> Result<(), session::InvariantError> {
        self.tally();
        let prev_copied = self.basis.pending_copied();
        self.spec.settings = next;
        let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());
        let (mut renewed, crashed) =
            state::State::renewed_with_crash(model, scaling, &self.state, crash)?;
        if matches!(
            next.dispatch.method,
            policy::Method::Primal | policy::Method::Sifting
        ) && !crashed
        {
            renewed.reposition_for_primal_cold(model)?;
        }
        self.proofs.proof.forget(&mut self.stats.counters);
        let path = self.stats.diagnostics.trace.path;
        self.stats.diagnostics.absorb(&self.proofs.proof.tallied());
        self.stats.diagnostics.trace.path = path;
        self.state = renewed;
        self.basis = shared_basis::Basis::new(scaling, next);
        self.engines = engine::EngineBank::new(scaling, next);
        if crashed {
            self.engines.dual_mut().mark_unweighed();
            self.basis.mark_crashed();
        }
        self.last_engine = super::ActiveEngine::default();
        *self.proofs.proof = proof::Proof::new();
        self.history.hot.forget();
        self.history.continuation = driver::Continuation::Fresh;
        self.history.warm_loaded = false;
        self.conclude(shared_basis::Optimum::Lost);
        let setup_cost = self.polish_setup_footprint(include_matrix_scan || crashed);
        self.basis
            .owe_copied(prev_copied.saturating_add(setup_cost));
        Ok(())
    }

    fn polish_setup_footprint(&self, include_matrix_scan: bool) -> u64 {
        let common = self
            .state
            .footprint()
            .saturating_add(self.basis.footprint());
        let engine_fp = match self.spec.settings.dispatch.method {
            policy::Method::Dual => common.saturating_add(self.engines.dual().footprint()),
            policy::Method::Primal => common.saturating_add(self.engines.primal_footprint()),
            policy::Method::Sifting => common
                .saturating_add(self.engines.dual().footprint())
                .saturating_add(self.engines.primal_footprint()),
            policy::Method::Auto => {
                if self.spec.settings.dispatch.warm_method == policy::WarmMethod::PreferDualOnWarm {
                    common.saturating_add(self.engines.dual().footprint())
                } else {
                    common
                        .saturating_add(self.engines.dual().footprint())
                        .saturating_add(self.engines.primal_footprint())
                }
            }
        };
        if include_matrix_scan {
            let scaling = self.spec.problem.scaling();
            let vars = u64::from(scaling.structurals()).saturating_add(u64::from(scaling.rows()));
            let nnz = u64::try_from(scaling.by_column().nonzeros()).unwrap_or(u64::MAX);
            engine_fp.saturating_add(vars).saturating_add(nnz)
        } else {
            engine_fp
        }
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
        self.engines.invalidate_primal_primals_for_box_change();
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
            self.spec.settings.dispatch.method,
            policy::Method::Primal | policy::Method::Sifting
        ) || (self.spec.settings.dispatch.method
            == policy::Method::Auto
            && self.spec.settings.dispatch.warm_method == policy::WarmMethod::Strict
            && was_optimal);
        let basis_factored =
            self.basis.inverse().status() == shared_basis::inverse::Status::Factored;
        if keep_primal_feasibility {
            self.basis.distrust();
            if basis_factored {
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
        if keep_primal_feasibility
            && basis_factored
            && self.last_engine == super::ActiveEngine::Primal
        {
            self.engines
                .preserve_primal_for_objective_replace(self.spec.problem.scaling());
        } else {
            self.engines
                .invalidate_non_dual(self.spec.problem.scaling());
        }
        self.tally();
        Ok(())
    }
}
