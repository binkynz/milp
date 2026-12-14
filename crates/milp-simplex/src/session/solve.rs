//! LP solve entrypoints, certified bound/proof confirmation, chunked continuation control, and root interior shifts.

use std::cmp::Ordering;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use milp_core::clock;

use crate::basis as shared_basis;
use crate::bound::{self, correction, evaluation, proof};
use crate::model::row;
use crate::solve::{self, solution, tableau};
use crate::{cert, dual, sifting, state};

fn merge_safe_bounds(
    first: Option<bound::Safe>,
    second: Option<bound::Safe>,
) -> Option<bound::Safe> {
    match (first, second) {
        (Some(a), Some(b)) => {
            let cmp = a
                .value()
                .compare(&b.value())
                .unwrap_or_else(|| a.value().approximate().total_cmp(&b.value().approximate()));
            if cmp == Ordering::Less {
                Some(b)
            } else {
                Some(a)
            }
        }
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

impl super::Session {
    /// Confirms that `binding` matches this engine's current trail position and row-set version.
    ///
    /// Fails with [`cert::ConfirmationError::Stale`] if the proof was created by another engine or
    /// before any box, objective, or row-set change.
    pub fn confirm(&self, binding: cert::Binding) -> Result<(), cert::ConfirmationError> {
        let mark = binding.mark();
        if self.history.trail.owns(mark)
            && self.history.trail.at(mark)
            && binding.version() == self.history.version
        {
            return Ok(());
        }

        Err(cert::ConfirmationError::Stale)
    }

    /// Confirms `farkas`'s state binding and re-verifies its exact Farkas infeasibility proof
    /// against the engine's current boxes and rows.
    ///
    /// Fails with [`cert::ConfirmationError::Stale`] if `farkas` is no longer bound to this engine's
    /// current state.
    pub fn verify(&self, farkas: &cert::Farkas) -> Result<bool, cert::ConfirmationError> {
        self.confirm(farkas.binding())?;

        Ok(proof::Verification::farkas(
            self.model(),
            &self.state,
            farkas.multipliers(),
        )?)
    }

    /// Solves the active LP under `request` (pivot budget, optional exact cutoff, and unsolved
    /// bound policy).
    ///
    /// If the previous call stopped with [`solve::Cause::Budget`] and no state-mutating method
    /// ran in between, the solve continues from where it stopped. Numerical difficulty returns
    /// `Ok(solve::Outcome::Unsolved(_))`; `Err(solve::Error)` indicates an internal invariant
    /// violation, after which only [`Engine::renew`](crate::session::Session::renew) restores a sound
    /// iterate.
    pub fn solve(&mut self, request: solve::Request) -> Result<solve::Outcome<'_>, solve::Error> {
        self.solve_with_cancel(request, None)
    }

    /// Confirms `primal_dual`'s state binding and re-verifies its exact primal-dual optimality
    /// proof against the session's current boxes, objective, and rows using an internal
    /// deterministic clock inside a [`clock::DummyClockGuard`].
    pub fn verify_primal_dual(
        &self,
        cert: &cert::PrimalDual,
    ) -> Result<bool, cert::ConfirmationError> {
        let mut clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        self.verify_primal_dual_with_clock(cert, &mut clock)
    }

    /// Confirms `primal_dual`'s state binding and re-verifies its exact primal-dual optimality
    /// proof under `clock` (guarded by [`clock::DummyClockGuard`] so verification consumes no
    /// caller search ticks).
    pub fn verify_primal_dual_with_clock(
        &self,
        cert: &cert::PrimalDual,
        clock: &mut clock::DetClock,
    ) -> Result<bool, cert::ConfirmationError> {
        self.confirm(cert.binding())?;
        if self.last_vertex_confirmation() != solve::solution::VertexConfirmation::Confirmed
            || cert.safe_bound().is_none()
        {
            return Ok(false);
        }

        cert.verify_with_clock(clock, cert.binding()).map(|()| true)
    }

    /// Confirms `farkas`'s state binding and re-verifies its exact Farkas infeasibility proof under
    /// `clock` inside a [`clock::DummyClockGuard`].
    pub fn verify_with_clock(
        &self,
        farkas: &cert::Farkas,
        clock: &mut clock::DetClock,
    ) -> Result<bool, cert::ConfirmationError> {
        self.confirm(farkas.binding())?;

        Ok(proof::Verification::farkas_guarded(
            self.model(),
            &self.state,
            farkas.multipliers(),
            clock,
        )?)
    }

    /// Solves the active LP under `request` while cooperatively polling `cancel`.
    ///
    /// When `cancel` is observed as `true` (with relaxed ordering) before or during factorization
    /// or pivoting, the solve stops promptly with [`solve::Outcome::Unsolved`] carrying
    /// [`solve::Cause::Cancelled`] and `bound: None`. Any partial LU factorization is marked
    /// unfactored and continuation is reset to fresh so a subsequent uncancelled
    /// [`Engine::solve`](crate::session::Session::solve) refactorizes from the current basis and converges
    /// cleanly.
    pub fn solve_with_cancel(
        &mut self,
        request: solve::Request,
        cancel: Option<&AtomicBool>,
    ) -> Result<solve::Outcome<'_>, solve::Error> {
        let mut clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        self.solve_with_clock(request, cancel, &mut clock)
    }

    /// Solves the active LP under `request` while cooperatively polling `cancel` and accounting all
    /// engine, factorization, update, and exact-correction work onto `clock` inside a scoped
    /// [`clock::QuantizedCap`] frame (`request.budget.work`).
    pub fn solve_with_clock(
        &mut self,
        request: solve::Request,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<solve::Outcome<'_>, solve::Error> {
        let mut frame = clock.push_frame(request.budget.work);
        if cancel.is_some_and(|flag| flag.load(AtomicOrdering::Relaxed)) {
            let _ = frame.finish();
            self.history.continuation = run::Continuation::Fresh;
            self.conclude_all(dual::Optimum::Lost);
            self.proofs.proof.unbind();
            return Ok(solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Cancelled,
                bound: None,
            }));
        }

        let prev_engine = self.last_engine;
        let prev_effective = self.effective_last_engine();
        let is_warm = self.stats.counters.solves > 0 || self.history.warm_loaded;
        let active = self.select_engine(frame.clock_mut())?;
        let switching_engine = self.history.continuation == run::Continuation::Fresh
            && active != prev_engine
            && active != prev_effective;
        if switching_engine {
            self.basis.distrust();
        }
        self.last_engine = active;
        let start_basis = match active {
            super::ActiveEngine::Dual => self.dual.start_basis(),
            super::ActiveEngine::Primal | super::ActiveEngine::Sifting => self.primal.start_basis(),
        };
        let before_pivots = self.stats.counters.pivots;
        let fresh = self.history.continuation == run::Continuation::Fresh;
        if active == super::ActiveEngine::Primal
            && self.spec.settings.method == crate::policy::Method::Auto
            && fresh
            && self.stats.counters.solves == 0
            && !self.history.warm_loaded
            && self.basis.inverse().status() == shared_basis::inverse::Status::Unfactored
            && start_basis == dual::session::StartBasis::Slack
        {
            self.state
                .reposition_for_primal_cold(self.spec.problem.model());
        }
        match active {
            super::ActiveEngine::Dual => {
                let copied = self.dual.take_copied().max(self.primal.take_copied());
                if copied > 0 {
                    self.dual.owe_copied(copied);
                }
            }
            super::ActiveEngine::Primal => {
                let copied = self.primal.take_copied().max(self.dual.take_copied());
                if copied > 0 {
                    self.primal.owe_copied(copied);
                }
            }
            super::ActiveEngine::Sifting => {}
        }
        let mut ended = self.run_once_with(active, request, cancel, frame.clock_mut());

        let cancelled_pre_pivot = self.stats.counters.pivots == before_pivots
            && matches!(
                ended,
                Ok(run::Ended::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Cancelled,
                    ..
                }))
            );
        if !cancelled_pre_pivot {
            self.dual.clear_start_basis();
            self.primal.clear_start_basis();
        }

        // A crashed starting basis that fails LU factorization/residual before any pivot falls back
        // once to the all-logical slack basis while preserving caller boxes and active objective.
        if start_basis == dual::session::StartBasis::Crashed
            && fresh
            && self.stats.counters.pivots == before_pivots
            && matches!(
                ended,
                Ok(run::Ended::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Numerical(
                        solve::Trouble::Singular | solve::Trouble::Residual
                    ),
                    ..
                }))
            )
        {
            match self.effective_last_engine() {
                super::ActiveEngine::Dual => self
                    .dual
                    .flush_touched_to_clock(&mut self.basis, frame.clock_mut()),
                super::ActiveEngine::Primal | super::ActiveEngine::Sifting => self
                    .primal
                    .flush_touched_to_clock(&mut self.basis, frame.clock_mut()),
            }
            self.tally();
            let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());
            let mut renewed = state::State::renewed(model, scaling, &self.state)?;
            if active == super::ActiveEngine::Primal {
                renewed.reposition_for_primal_cold(model);
            }
            self.proofs.proof.forget(&mut self.stats.counters);
            let path = self.stats.diagnostics.trace.path;
            self.stats.diagnostics.absorb(&self.proofs.proof.tallied());
            self.stats.diagnostics.trace.path = path;
            self.state = renewed;
            self.basis = shared_basis::Basis::new(scaling, self.spec.settings);
            self.dual = dual::Dual::new(scaling, self.spec.settings);
            self.primal = crate::primal::Primal::new(scaling, self.spec.settings);
            self.sifting = sifting::Sifting::new(scaling, self.spec.settings);
            self.proofs.proof = proof::Proof::new(model.rows(), model.columns());
            self.history.hot.forget();
            self.history.continuation = run::Continuation::Fresh;
            ended = self.run_once_with(active, request, cancel, frame.clock_mut());
        }

        // Under `Method::Auto`, retry once with the complementary engine if numerical trouble stopped
        // the primary solve before exhausting budget/cancellation (skipping direct full-matrix
        // Primal retries after Dual on wide matrices where sifting dominates full pricing), while
        // preserving whichever exact safe dual bound is tighter.
        let skip_primal_complement = active == super::ActiveEngine::Dual
            && (super::auto::exceeds_sift_upper_bound(
                self.spec.problem.model(),
                &self.spec.settings.sifting,
            ) || (self.spec.settings.warm_method
                == crate::policy::WarmMethod::PreferDualOnWarm
                && is_warm));
        if self.spec.settings.method == crate::policy::Method::Auto
            && !skip_primal_complement
            && matches!(
                ended,
                Ok(run::Ended::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Numerical(_),
                    ..
                }))
            )
            && !frame.clock_mut().is_frame_expired()
        {
            let first_bound = match &ended {
                Ok(run::Ended::Unsolved(unsolved)) => unsolved.bound,
                _ => None,
            };
            match self.effective_last_engine() {
                super::ActiveEngine::Dual => self
                    .dual
                    .flush_touched_to_clock(&mut self.basis, frame.clock_mut()),
                super::ActiveEngine::Primal | super::ActiveEngine::Sifting => self
                    .primal
                    .flush_touched_to_clock(&mut self.basis, frame.clock_mut()),
            }
            let complement = active.other();
            self.sifting.invalidate_stage();
            self.last_engine = complement;
            self.history.continuation = run::Continuation::Fresh;
            self.basis.distrust();
            ended = self.run_once_with(complement, request, cancel, frame.clock_mut());
            if let Ok(run::Ended::Unsolved(ref mut second)) = ended {
                second.bound = merge_safe_bounds(first_bound, second.bound);
            }
        }

        self.history.continuation = ended
            .as_ref()
            .map_or(run::Continuation::Fresh, run::Continuation::after);
        let optimum = match ended {
            Ok(run::Ended::Optimal) => dual::Optimum::Factored,
            Ok(run::Ended::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                ..
            })) => dual::Optimum::Stopped,
            Ok(run::Ended::Unsolved(solve::Unsolved {
                cause: solve::Cause::Cancelled,
                ..
            })) => dual::Optimum::Lost,
            Ok(run::Ended::Unsolved(_)) => dual::Optimum::Troubled,
            Ok(run::Ended::StartBudget) => dual::Optimum::Lost,
            _ => dual::Optimum::Lost,
        };
        match self.effective_last_engine() {
            super::ActiveEngine::Dual => {
                self.dual.conclude(optimum);
                self.primal.conclude(dual::Optimum::Lost);
                self.dual
                    .flush_touched_to_clock(&mut self.basis, frame.clock_mut());
            }
            super::ActiveEngine::Primal | super::ActiveEngine::Sifting => {
                self.primal.conclude(optimum);
                self.dual.conclude(dual::Optimum::Lost);
                self.primal
                    .flush_touched_to_clock(&mut self.basis, frame.clock_mut());
            }
        }
        let upkeep = self.state.take_upkeep();
        if upkeep > 0 {
            frame
                .clock_mut()
                .record(clock::CounterFamily::Engine, upkeep);
            self.stats.counters.touched.linear.price = self
                .stats
                .counters
                .touched
                .linear
                .price
                .saturating_add(upkeep);
        }
        let _ = frame.finish();
        let ended = ended?;
        self.tally();

        Ok(match ended {
            run::Ended::Optimal => solve::Outcome::Optimal(solution::View::new(self)),
            run::Ended::Infeasible(farkas) => solve::Outcome::Infeasible(farkas),
            run::Ended::Cutoff(bound) => solve::Outcome::Cutoff(bound),
            run::Ended::Unsolved(unsolved) => solve::Outcome::Unsolved(unsolved),
            run::Ended::StartBudget => solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                bound: None,
            }),
        })
    }

    fn run_once_with(
        &mut self,
        active: super::ActiveEngine,
        request: solve::Request,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<run::Ended, solve::Error> {
        let run = run::Run::new(
            &self.spec.problem,
            &mut self.state,
            &mut self.basis,
            (&mut self.dual, &mut self.primal, &mut self.sifting, active),
            &mut self.proofs.proof,
            &mut self.stats.counters,
            cert::Binding::new(self.history.trail.mark(), self.history.version),
        );

        let out = run.solve(request, self.history.continuation, cancel, clock);
        match active {
            super::ActiveEngine::Dual => {
                self.primal.clear_copied();
                self.sifting.clear_copied();
            }
            super::ActiveEngine::Primal => {
                self.dual.clear_copied();
                self.sifting.clear_copied();
            }
            super::ActiveEngine::Sifting => {
                if self.sifting.terminal_family() == super::ActiveEngine::Dual {
                    self.primal.clear_copied();
                } else {
                    self.dual.clear_copied();
                }
            }
        }
        out
    }

    /// Borrows a read-only [`tableau::Tableau`] over the last verified optimum's basis and factor,
    /// or returns `None` if the last solve did not end optimal or state has changed since.
    pub fn tableau(&mut self) -> Option<tableau::Tableau<'_>> {
        let identity = self.history.trail.engine();

        (self.last_optimum() == dual::Optimum::Factored)
            .then(|| tableau::Tableau::new(identity, self))
    }

    /// Borrows a read-only floating-point [`solution::Iterate`] over the last optimal or
    /// budget-stopped solve's iterate while unchanged, or returns `None` otherwise.
    ///
    /// Reading through the returned view charges no work and does not disturb continuation.
    pub fn iterate(&self) -> Option<solution::Iterate<'_>> {
        matches!(
            self.last_optimum(),
            dual::Optimum::Factored | dual::Optimum::Stopped
        )
        .then(|| solution::Iterate::new(self))
    }
}

impl super::Session {
    /// Evaluates the exact safe dual lower bound at the stopped iterate of the most recent
    /// [`solve::Outcome::Unsolved`] solve while unchanged.
    ///
    /// Returns `Ok(None)` if the last solve did not stop short of an optimum, if state changed
    /// since, or if exact evaluation overflows or cannot avoid a steering side. Charges its pass
    /// and any correction work to the engine's counters.
    pub fn bound(&mut self) -> Result<Option<bound::Safe>, solve::Error> {
        let mut clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        self.bound_with_clock(&mut clock)
    }

    /// Evaluates the exact safe dual lower bound as [`Session::bound`](crate::session::Session::bound)
    /// does, also recording its pass and any correction work onto `clock`.
    pub fn bound_with_clock(
        &mut self,
        clock: &mut clock::DetClock,
    ) -> Result<Option<bound::Safe>, solve::Error> {
        self.bound_with_policy(evaluation::CorrectionPolicy::Allow, clock)
    }

    /// Evaluates the exact safe dual lower bound at the stopped iterate directly from the rounded
    /// dyadic multipliers without running free-column correction, recording its pass onto `clock`.
    pub fn bound_direct_with_clock(
        &mut self,
        clock: &mut clock::DetClock,
    ) -> Result<Option<bound::Safe>, solve::Error> {
        self.bound_with_policy(evaluation::CorrectionPolicy::Skip, clock)
    }

    fn bound_with_policy(
        &mut self,
        correction: evaluation::CorrectionPolicy,
        clock: &mut clock::DetClock,
    ) -> Result<Option<bound::Safe>, solve::Error> {
        if !matches!(
            self.last_optimum(),
            dual::Optimum::Stopped | dual::Optimum::Troubled
        ) {
            return Ok(None);
        }

        let binding = cert::Binding::new(self.history.trail.mark(), self.history.version);
        let current = self.proofs.proof.current_with_clock(
            (self.spec.problem.model(), self.spec.problem.scaling()),
            &self.state,
            binding,
            &mut self.stats.counters,
            correction,
            clock,
        )?;
        let (value, held) =
            shared_basis::verification::Held::better(current, self.last_held(binding));
        if held {
            self.proofs.proof.unbind();
        }
        Ok(value.map(|value| bound::Safe::new(value, binding)))
    }

    /// Attempts to recover an exact safe dual bound for a root or relaxation reading whose
    /// free-column correction was refused, by shifting its multipliers toward a verified interior
    /// dual point found within `cap` auxiliary pivots.
    ///
    /// Returns `Ok(None)` if no eligible refused reading stands on the engine, if state changed, or
    /// if no valid shift exists. Auxiliary LP work and exact verification/projection/shift
    /// operations are counted in [`Engine::counters`](crate::session::Session::counters). Resets any
    /// previously stored [`Engine::root_multipliers`](crate::session::Session::root_multipliers) at the
    /// start of each call.
    pub fn root_bound(&mut self, cap: solve::Pivots) -> Result<Option<bound::Safe>, solve::Error> {
        let mut clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        self.root_bound_with_clock(cap, &mut clock)
    }

    /// Attempts the shifted exact safe dual bound as
    /// [`Session::root_bound`](crate::session::Session::root_bound) does, also recording the
    /// optimum's evaluation, the auxiliary LP solves and the exact verification, projection and
    /// shift work onto `clock`.
    pub fn root_bound_with_clock(
        &mut self,
        cap: solve::Pivots,
        clock: &mut clock::DetClock,
    ) -> Result<Option<bound::Safe>, solve::Error> {
        self.proofs.root.forget();
        let binding = self.binding();
        let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());
        let evaluated = match self.last_optimum() {
            dual::Optimum::Factored => {
                self.proofs
                    .proof
                    .optimum_with_clock(model, scaling, &self.state, clock)?
            }
            dual::Optimum::Stopped | dual::Optimum::Troubled => self.proofs.proof.last(binding),
            dual::Optimum::Lost => None,
        };
        let Some(evaluated) = evaluated else {
            return Ok(None);
        };

        let value = self.proofs.root.bound(
            evaluated,
            (model, scaling, &self.state),
            (cap, binding),
            (&mut self.stats.counters, &mut self.stats.diagnostics),
            clock,
        )?;
        Ok(value.map(|value| bound::Safe::new(value, binding)))
    }

    /// Returns the exact non-dyadic row multipliers behind the bound returned by the last
    /// [`Engine::root_bound`](crate::session::Session::root_bound) call, paired with its
    /// [`cert::Binding`].
    ///
    /// Built lazily on demand without adding to engine counters. Returns `None` if the last
    /// [`Engine::root_bound`](crate::session::Session::root_bound) returned no bound, if engine state
    /// changed since, or if any multiplier exceeds 384-bit [`milp_exact::value::Value`] limits.
    pub fn root_multipliers(&self) -> Option<(cert::Binding, correction::Correction)> {
        self.proofs.root.multipliers(self.binding())
    }

    /// Captures the exact bound inputs of the most recent
    /// [`solve::Outcome::Unsolved`] iterate relative to
    /// anchor mark `since` for later evaluation by
    /// [`Engine::evaluate_deferred`](crate::session::Session::evaluate_deferred).
    ///
    /// Counts the bound pass immediately while deferring exact arithmetic (and overflow counting)
    /// until evaluation. Returns `Ok(None)` if the last solve did not stop short of an optimum.
    pub fn defer_bound(
        &mut self,
        since: super::trail::Mark,
    ) -> Result<Option<bound::deferred::Deferred>, solve::Error> {
        if !matches!(
            self.last_optimum(),
            dual::Optimum::Stopped | dual::Optimum::Troubled
        ) {
            return Ok(None);
        }

        let deferred = self.deferred(since)?;
        self.stats
            .counters
            .passed_bound(self.spec.problem.model().pass());
        Ok(Some(deferred))
    }

    /// Evaluates a [`bound::deferred::Deferred`] bound captured by
    /// [`solution::View::defer`](crate::solve::solution::View::defer) or
    /// [`Engine::defer_bound`](crate::session::Session::defer_bound), reproducing eager exact evaluation
    /// bit for bit.
    ///
    /// Requires the engine to stand at the capture's anchor mark with the same row-set version and
    /// active objective; otherwise fails with [`solve::Error::Invariant`].
    pub fn evaluate_deferred(
        &mut self,
        deferred: &bound::deferred::Deferred,
    ) -> Result<Option<bound::Safe>, solve::Error> {
        let (reading, effort) = deferred.evaluate(
            (self.spec.problem.model(), self.spec.problem.scaling()),
            &self.state,
            &self.history.trail,
            self.history.version,
        )?;
        self.stats.counters.read(reading);
        self.stats.counters.corrected(effort);
        self.stats.diagnostics.read(reading);

        let (value, _) = shared_basis::verification::Held::better(reading.value(), deferred.held());
        Ok(value.map(|value| bound::Safe::new(value, deferred.binding())))
    }

    /// Returns the non-zero dyadic row multipliers behind the most recent stopped-solve bound,
    /// [`Engine::bound`](crate::session::Session::bound), or cutoff bound, paired with its
    /// [`cert::Binding`].
    ///
    /// Returns `None` if no such uncorrected dyadic bound is current (for example, if a correction
    /// or held retry bound won, or rows were deactivated/reactivated since).
    pub fn multipliers(&self) -> Option<(cert::Binding, &[(row::Id, bound::Multiplier)])> {
        self.proofs.proof.current_multipliers()
    }

    /// Returns the 384-bit corrected multipliers behind the most recent stopped-solve bound,
    /// [`Engine::bound`](crate::session::Session::bound), or cutoff bound, paired with its
    /// [`cert::Binding`].
    ///
    /// Returns `None` for uncorrected dyadic bounds (use
    /// [`Engine::multipliers`](crate::session::Session::multipliers)) or wide-pass bounds whose parts
    /// exceeded 384 bits (use [`Engine::wide_correction`](crate::session::Session::wide_correction)).
    pub fn correction(&self) -> Option<(cert::Binding, &correction::Correction)> {
        self.proofs.proof.current_correction()
    }

    /// Returns the multi-limb exact multipliers behind the most recent stopped-solve bound,
    /// [`Engine::bound`](crate::session::Session::bound), or cutoff bound when the wide correction pass
    /// succeeded and [`Engine::correction`](crate::session::Session::correction) is `None`.
    ///
    /// Built lazily on demand without adding to engine counters.
    pub fn wide_correction(&self) -> Option<(cert::Binding, bound::correction::listing::Listing)> {
        let (binding, widened) = self.proofs.proof.current_widened()?;
        Some((binding, widened.listing()?))
    }

    /// Evaluates an exact safe dual lower bound from caller-supplied floating-point row duals
    /// against the engine's current boxes and rows.
    ///
    /// Returns `None` if exact evaluation overflows or relies on a steering side without a valid
    /// correction. Any free-column correction work performed is recorded in
    /// [`Engine::counters`](crate::session::Session::counters).
    pub fn safe_bound(
        &mut self,
        duals: impl IntoIterator<Item = (row::Id, f64)>,
    ) -> Option<bound::Safe> {
        self.safe_bound_corrected(duals).map(|(safe, _)| safe)
    }

    /// Like [`Engine::safe_bound`](crate::session::Session::safe_bound), also returning the
    /// [`correction::Correction`] multipliers whenever a free-column correction yields multipliers
    /// representable as 384-bit [`milp_exact::value::Value`]s (`None` for uncorrected bounds,
    /// wide-floored bounds, or wide-pass bounds whose multipliers exceed 384 bits).
    pub fn safe_bound_corrected(
        &mut self,
        duals: impl IntoIterator<Item = (row::Id, f64)>,
    ) -> Option<(bound::Safe, Option<correction::Correction>)> {
        let bound = proof::Proof::duals(
            self.spec.problem.model(),
            self.spec.problem.scaling(),
            &self.state,
            duals,
            &mut self.stats.counters,
        );
        bound.map(|(value, correction)| (bound::Safe::new(value, self.binding()), correction))
    }

    // The iterate as it stands, kept for its exact bound, uncounted; a stop short of an optimum
    // keeps the bound its retry held with it, as `bound` reads it, and an optimum keeps none, as
    // a view's `safe` reads none.
    pub(crate) fn deferred(
        &self,
        since: super::trail::Mark,
    ) -> Result<bound::deferred::Deferred, super::InvariantError> {
        let binding = self.binding();
        let held = match self.last_optimum() {
            dual::Optimum::Stopped | dual::Optimum::Troubled => self.last_held(binding),
            dual::Optimum::Factored | dual::Optimum::Lost => None,
        };
        bound::deferred::Deferred::capture(
            (self.spec.problem.model(), self.spec.problem.scaling()),
            &self.state,
            &self.history.trail,
            since,
            (binding, held),
        )
    }
}

// Dual simplex exit-dispatch and continuation driver.
pub(in crate::session) mod run {
    use std::sync::atomic::AtomicBool;

    use milp_core::clock;

    use crate::basis::{self as shared_basis, verification};
    use crate::bound::{self, evaluation, kernel::vertex, proof};
    use crate::dual::{self, iteration};
    use crate::{cert, counter, primal, sifting, solve, state};

    // Whether the next solve picks up the iterations where the last one stopped. Only a solve that
    // ran out of its budget leaves them to pick up, and only until a box, row, objective or basis
    // changes. A continued solve renews only its pivot budget and its cutoff, and keeps everything
    // else a fresh solve's prologue would reset, whatever is added to that prologue later: that is
    // what makes a solve cut into chunks pivot as one solve does.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::session) enum Continuation {
        Fresh,
        Continuing,
    }

    // How a solve ended, before an optimum is given its view of the engine.
    pub(in crate::session) enum Ended {
        Optimal,
        Infeasible(cert::Farkas),
        Cutoff(bound::Safe),
        Unsolved(solve::Unsolved),
        StartBudget,
    }

    // One solve on the engine's parts: dual or primal simplex exits turned into next steps until
    // one ends the solve.
    pub(super) struct Run<'e> {
        problem: &'e super::super::Problem,
        state: &'e mut state::State,
        basis: &'e mut shared_basis::Basis,
        dual: &'e mut dual::Dual,
        primal: &'e mut primal::Primal,
        sifting: &'e mut sifting::Sifting,
        active: super::super::ActiveEngine,
        proof: &'e mut proof::Proof,
        counters: &'e mut counter::Counters,
        binding: cert::Binding,
    }

    impl Continuation {
        pub(in crate::session) fn after(ended: &Ended) -> Continuation {
            match ended {
                Ended::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Budget,
                    ..
                }) => Continuation::Continuing,
                Ended::Unsolved(_)
                | Ended::Optimal
                | Ended::Infeasible(_)
                | Ended::Cutoff(_)
                | Ended::StartBudget => Continuation::Fresh,
            }
        }
    }

    impl<'e> Run<'e> {
        pub(super) fn new(
            problem: &'e super::super::Problem,
            state: &'e mut state::State,
            basis: &'e mut shared_basis::Basis,
            (dual, primal, sifting, active): (
                &'e mut dual::Dual,
                &'e mut primal::Primal,
                &'e mut sifting::Sifting,
                super::super::ActiveEngine,
            ),
            proof: &'e mut proof::Proof,
            counters: &'e mut counter::Counters,
            binding: cert::Binding,
        ) -> Run<'e> {
            Run {
                problem,
                state,
                basis,
                dual,
                primal,
                sifting,
                active,
                proof,
                counters,
                binding,
            }
        }

        fn effective_engine(&self) -> super::super::ActiveEngine {
            match self.active {
                super::super::ActiveEngine::Dual => super::super::ActiveEngine::Dual,
                super::super::ActiveEngine::Primal => super::super::ActiveEngine::Primal,
                super::super::ActiveEngine::Sifting => self.sifting.terminal_family(),
            }
        }

        pub(super) fn solve(
            mut self,
            request: solve::Request,
            continuation: Continuation,
            cancel: Option<&AtomicBool>,
            clock: &mut clock::DetClock,
        ) -> Result<Ended, solve::Error> {
            let problem = self.problem;
            let (model, scaling) = (problem.model(), problem.scaling());

            self.counters.solved();
            self.proof.forget(self.counters);
            match continuation {
                Continuation::Continuing => match self.active {
                    super::super::ActiveEngine::Dual => self.dual.proceed(
                        self.state,
                        self.counters,
                        request.budget.pivots,
                        request.cutoff,
                    ),
                    super::super::ActiveEngine::Primal => {
                        self.primal
                            .proceed(self.state, self.counters, request.budget.pivots)
                    }
                    super::super::ActiveEngine::Sifting => self.sifting.proceed(
                        (&mut *self.dual, &mut *self.primal),
                        self.state,
                        self.counters,
                        request.budget.pivots,
                        request.cutoff,
                    ),
                },
                Continuation::Fresh => {
                    let start = match self.active {
                        super::super::ActiveEngine::Dual => {
                            let cutoff =
                                verification::Retry::scaled_cutoff(self.state, request.cutoff);
                            self.dual.begin(self.basis, request.budget.pivots, cutoff);
                            self.dual.start(
                                self.basis,
                                self.state,
                                scaling,
                                self.counters,
                                cancel,
                                clock,
                            )?
                        }
                        super::super::ActiveEngine::Primal => {
                            self.primal.begin(self.basis, request.budget.pivots);
                            self.primal.start(
                                self.basis,
                                self.state,
                                primal::RunEnv {
                                    model,
                                    scaling,
                                    counters: self.counters,
                                    cancel,
                                },
                                clock,
                            )?
                        }
                        super::super::ActiveEngine::Sifting => {
                            self.sifting.begin(
                                self.basis,
                                self.primal,
                                request.budget.pivots,
                                self.counters.pivots,
                            );
                            self.sifting.start(
                                model,
                                self.state,
                                self.basis,
                                (&mut *self.dual, &mut *self.primal),
                                cancel,
                                clock,
                            )
                        }
                    };
                    match start {
                        dual::StartOutcome::Started => {}
                        dual::StartOutcome::Cancelled => {
                            self.leave_engine(None, clock);
                            self.proof.unbind();
                            return Ok(Ended::Unsolved(solve::Unsolved {
                                cause: solve::Cause::Cancelled,
                                bound: None,
                            }));
                        }
                        dual::StartOutcome::Budget => {
                            self.leave_engine(None, clock);
                            self.proof.unbind();
                            return Ok(Ended::StartBudget);
                        }
                    }
                }
            }

            // Every return leaves the active objective at the model's exponent, before the proof
            // reads the iterate.
            let cause = loop {
                let scaled_cutoff = verification::Retry::scaled_cutoff(self.state, request.cutoff);
                let exit = match self.active {
                    super::super::ActiveEngine::Dual => self.dual.iterate(
                        self.basis,
                        self.state,
                        scaling,
                        self.counters,
                        cancel,
                        clock,
                    )?,
                    super::super::ActiveEngine::Primal => self.primal.iterate(
                        self.basis,
                        self.state,
                        primal::RunEnv {
                            model,
                            scaling,
                            counters: self.counters,
                            cancel,
                        },
                        clock,
                    )?,
                    super::super::ActiveEngine::Sifting => self.sifting.iterate(
                        self.basis,
                        self.state,
                        (self.dual, self.primal),
                        sifting::SiftEnv {
                            model,
                            scaling,
                            counters: self.counters,
                            cutoff: scaled_cutoff,
                            cancel,
                        },
                        request.budget.pivots,
                        clock,
                    )?,
                };
                let step = self.step(exit, request.cutoff, cancel, clock)?;
                let ending = match &step {
                    Step::Continue => continue,
                    Step::Stop(solve::Cause::Budget | solve::Cause::Cancelled) => None,
                    Step::Stop(solve::Cause::Numerical(trouble)) => Some(match trouble {
                        solve::Trouble::Dual => counter::diagnostics::Ending::Exhausted,
                        solve::Trouble::Vertex => counter::diagnostics::Ending::Vertex,
                        _ => counter::diagnostics::Ending::Troubled,
                    }),
                    Step::Optimal => Some(counter::diagnostics::Ending::Optimal),
                    Step::Infeasible(_) => Some(counter::diagnostics::Ending::Infeasible),
                    Step::Cutoff(_) => Some(counter::diagnostics::Ending::Cutoff),
                };
                self.leave_engine(ending, clock);
                match step {
                    Step::Continue => {}
                    Step::Stop(cause) => break cause,
                    Step::Optimal => {
                        self.proof.settle(self.counters);
                        return Ok(Ended::Optimal);
                    }
                    Step::Infeasible(farkas) => return Ok(Ended::Infeasible(farkas)),
                    Step::Cutoff(bound) => return Ok(Ended::Cutoff(bound)),
                }
            };

            if cause == solve::Cause::Cancelled {
                self.proof.unbind();
                return Ok(Ended::Unsolved(solve::Unsolved { cause, bound: None }));
            }

            // A bound left to the caller's asking leaves no multipliers behind either, so none from an
            // earlier solve are handed out as this one's. The optimum a retry rejected may have
            // proved more than the iterate the solve stops at: the larger of the two is the bound,
            // and a held one leaves no multipliers behind, since the scratch holds the iterate's.
            let bound = match request.bound {
                solve::Bound::Each | solve::Bound::Direct => {
                    let policy = if request.bound == solve::Bound::Each {
                        evaluation::CorrectionPolicy::Allow
                    } else {
                        evaluation::CorrectionPolicy::Skip
                    };
                    let current = self.proof.current_with_clock(
                        (model, scaling),
                        self.state,
                        self.binding,
                        self.counters,
                        policy,
                        clock,
                    )?;
                    let engine_held = match self.effective_engine() {
                        super::super::ActiveEngine::Dual => self.dual.held(self.binding),
                        super::super::ActiveEngine::Primal
                        | super::super::ActiveEngine::Sifting => self.primal.held(self.binding),
                    };
                    let (value, held) = verification::Held::better(current, engine_held);
                    if held {
                        self.proof.unbind();
                    }
                    value.map(|value| bound::Safe::new(value, self.binding))
                }
                solve::Bound::Asked | solve::Bound::SteeringOnly => {
                    self.proof.unbind();
                    None
                }
            };
            Ok(Ended::Unsolved(solve::Unsolved { cause, bound }))
        }

        fn leave_engine(
            &mut self,
            ending: Option<counter::diagnostics::Ending>,
            clock: &mut clock::DetClock,
        ) {
            match self.effective_engine() {
                super::super::ActiveEngine::Dual => {
                    self.dual
                        .leave(self.basis, self.state, self.counters, ending, clock);
                }
                super::super::ActiveEngine::Primal | super::super::ActiveEngine::Sifting => {
                    self.primal
                        .leave(self.basis, self.state, self.counters, ending, clock);
                }
            }
        }

        // A candidate ray proves infeasibility only once certified exactly, and a cutoff only once
        // the exact bound exceeds it; the working objective only says when to look.
        fn step(
            &mut self,
            exit: iteration::Exit,
            cutoff: Option<i64>,
            cancel: Option<&AtomicBool>,
            clock: &mut clock::DetClock,
        ) -> Result<Step, solve::Error> {
            let (model, scaling) = (self.problem.model(), self.problem.scaling());

            Ok(match exit {
                iteration::Exit::Optimal => {
                    let eff = self.effective_engine();
                    let scope = match eff {
                        super::super::ActiveEngine::Dual => self.dual.scope(),
                        super::super::ActiveEngine::Primal
                        | super::super::ActiveEngine::Sifting => self.primal.scope(),
                    };
                    let fit =
                        self.proof
                            .confirm(model, scaling, self.state, self.counters, scope)?;
                    let settled = match fit {
                        vertex::Fit::Within => dual::session::Settlement::Settled,
                        vertex::Fit::Outside => match eff {
                            super::super::ActiveEngine::Dual => self.dual.unconfirmed(
                                self.basis,
                                model,
                                self.state,
                                scaling,
                                self.counters,
                                cancel,
                            )?,
                            super::super::ActiveEngine::Primal
                            | super::super::ActiveEngine::Sifting => self.primal.unconfirmed(
                                self.basis,
                                self.state,
                                primal::RunEnv {
                                    model,
                                    scaling,
                                    counters: self.counters,
                                    cancel,
                                },
                            )?,
                        },
                    };
                    match settled {
                        dual::session::Settlement::Settled => {
                            let ruling = match eff {
                                super::super::ActiveEngine::Dual => {
                                    self.dual.check(self.basis, self.state, scaling)?
                                }
                                super::super::ActiveEngine::Primal
                                | super::super::ActiveEngine::Sifting => {
                                    self.primal.check(self.basis, self.state, scaling)?
                                }
                            };
                            match ruling {
                                verification::Ruling::Optimal => Step::Optimal,
                                verification::Ruling::Recheck => Step::Continue,
                                verification::Ruling::Retry(exponent) => {
                                    let already_retrying = match eff {
                                        super::super::ActiveEngine::Dual => self.dual.retrying(),
                                        super::super::ActiveEngine::Primal
                                        | super::super::ActiveEngine::Sifting => {
                                            self.primal.retrying()
                                        }
                                    };
                                    if !already_retrying {
                                        let value = self.proof.leaving(
                                            model,
                                            scaling,
                                            self.state,
                                            self.counters,
                                        )?;
                                        let held = value.map(|value| {
                                            verification::Held::new(value, self.binding)
                                        });
                                        match eff {
                                            super::super::ActiveEngine::Dual => {
                                                self.dual.hold(held);
                                            }
                                            super::super::ActiveEngine::Primal
                                            | super::super::ActiveEngine::Sifting => {
                                                self.primal.hold(held);
                                            }
                                        }
                                    }
                                    let outcome = match eff {
                                        super::super::ActiveEngine::Dual => self.dual.retry(
                                            self.basis,
                                            (self.state, scaling, self.counters),
                                            exponent,
                                            cutoff,
                                            cancel,
                                        )?,
                                        super::super::ActiveEngine::Primal
                                        | super::super::ActiveEngine::Sifting => {
                                            self.primal.retry(
                                                self.basis,
                                                self.state,
                                                primal::RunEnv {
                                                    model,
                                                    scaling,
                                                    counters: self.counters,
                                                    cancel,
                                                },
                                                exponent,
                                                clock,
                                            )?
                                        }
                                    };
                                    match outcome {
                                        dual::StartOutcome::Started => Step::Continue,
                                        dual::StartOutcome::Budget => {
                                            Step::Stop(solve::Cause::Budget)
                                        }
                                        dual::StartOutcome::Cancelled => {
                                            Step::Stop(solve::Cause::Cancelled)
                                        }
                                    }
                                }
                                // Stopped here rather than in the solver loop, so distrusted here.
                                verification::Ruling::Exhausted => {
                                    self.basis.distrust();
                                    Step::Stop(solve::Cause::Numerical(solve::Trouble::Dual))
                                }
                            }
                        }
                        dual::session::Settlement::Continue => Step::Continue,
                        dual::session::Settlement::Stop(cause) => Step::Stop(cause),
                    }
                }
                iteration::Exit::Budget => Step::Stop(solve::Cause::Budget),
                iteration::Exit::Cancelled => Step::Stop(solve::Cause::Cancelled),
                iteration::Exit::Trouble(trouble) => Step::Stop(solve::Cause::Numerical(trouble)),
                iteration::Exit::Cutoff => {
                    let Some(cutoff) = cutoff else {
                        return Ok(Step::Continue);
                    };
                    match self.proof.current_with_clock(
                        (model, scaling),
                        self.state,
                        self.binding,
                        self.counters,
                        evaluation::CorrectionPolicy::Allow,
                        clock,
                    )? {
                        Some(value) if value.exceeds(cutoff) => {
                            Step::Cutoff(bound::Safe::new(value, self.binding))
                        }
                        _ => Step::Continue,
                    }
                }
                iteration::Exit::Ray {
                    position,
                    direction,
                } => {
                    let ray = proof::Ray {
                        rho: self.basis.workspace().rho(),
                        direction,
                        binding: self.binding,
                    };
                    let farkas =
                        self.proof
                            .certify(model, scaling, self.state, ray, self.counters)?;
                    if let Some(farkas) = farkas {
                        return Ok(Step::Infeasible(farkas));
                    }

                    // A failed certificate sends the row back through the recovery ladder.
                    let eff = self.effective_engine();
                    let env = shared_basis::VerifyEnv {
                        state: self.state,
                        scaling,
                        counters: self.counters,
                        cancel,
                    };
                    let stop = match eff {
                        super::super::ActiveEngine::Dual => {
                            self.dual.uncertified(self.basis, position, env)?
                        }
                        super::super::ActiveEngine::Primal
                        | super::super::ActiveEngine::Sifting => self
                            .primal
                            .uncertified(self.basis, position, model, env, clock)?,
                    };
                    stop.map_or(Step::Continue, Step::Stop)
                }
            })
        }
    }

    // What the engine does after one exit of the dual simplex.
    enum Step {
        Continue,
        Stop(solve::Cause),
        Optimal,
        Infeasible(cert::Farkas),
        Cutoff(bound::Safe),
    }
}

// Project-and-shift and auxiliary LP for an interior dual point.
pub(in crate::session) mod root {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_exact::value;

    use crate::bound::evaluation;
    use crate::bound::proof::{self, shift};
    use crate::bound::{correction, effort};
    use crate::counter::{self, diagnostics as counter_diag};
    use crate::index::Key as _;
    use crate::model::{self, builder, column, objective, row, term};
    use crate::session;
    use crate::{cert, policy, scale, slot, solve, state};

    // A caller's request for a root or relaxation reading the correction refused: where it refused
    // for the kernel's size, Hadamard's bound or a contradiction, the reading's multipliers, with
    // their free columns projected, are shifted toward an interior dual point y* by the least step
    // that leaves every sign right, and that bound is read. The engine cannot tell a root from a node,
    // so only this request runs it; no bound, deferred bound or solve does, and a reading that holds
    // or corrects is never touched. y* is found once per objective, by the auxiliary LP within the
    // caller's pivot cap and its exact check, and kept until the objective changes, a refusal with it:
    // rows are only ever appended, deactivated or reactivated, so a point found over fewer rows is
    // read with a zero multiplier on each row appended since, and the shift checks every sign of
    // the combination again, so a cut round's new rows never solve the auxiliary LP again. The
    // auxiliary solves' pivots and touched entries join the counters; the check, the projections and
    // the shift count apart, each in its own kind, with their passes as the bound's and their
    // bookkeeping among the from-scratch passes. The last shift that gave a bound keeps its
    // combination, as built, with the binding it was proved against, its exponent and the row
    // pairs it was combined from, so the multipliers behind it and the rows it moved can be handed
    // out on request; every other request drops it, and nothing is computed from it until asked.
    #[derive(Clone, Debug, Default)]
    pub(in crate::session) struct Root {
        found: Option<CachedInterior>,
        last: Option<LastShifted>,
    }

    impl Root {
        // The shifted bound of `evaluated`'s refused reading, or none where it was not refused for
        // one of those causes or the shift gave none, each try counted; a point not yet found is
        // sought within `cap` pivots. The shift's combination is kept against `binding`.
        pub(in crate::session) fn bound(
            &mut self,
            evaluated: &proof::Evaluated,
            (model, scaling, state): (&model::Model, &scale::Scaling, &state::State),
            (cap, binding): (solve::Pivots, cert::Binding),
            (counters, diagnostics): (&mut counter::Counters, &mut counter_diag::Diagnostics),
            clock: &mut clock::DetClock,
        ) -> Result<Option<value::Value>, session::InvariantError> {
            self.forget();
            let shifts = evaluated
                .effort()
                .refusal()
                .is_some_and(effort::Refusal::shifts);
            if evaluated.reading() != Some(evaluation::Reading::Refused) || !shifts {
                return Ok(None);
            }

            let mut efforts = [effort::Effort::default(); 3];
            let [verified, projected, shifted] = &mut efforts;
            let id = state.costs().objective();
            let objective = model.objective(id).unwrap_or_default();
            let (scaled, reduced, common) = evaluated.evaluation().parts();
            let barred = shift::Interior::barred(model, state);

            let current = matches!(&self.found, Some(cached) if cached.objective == id);
            if !current {
                let largest = scaled
                    .values()
                    .iter()
                    .map(|&value| (value as f64 * scale::Scaling::power(-i32::from(common))).abs())
                    .fold(0.0, f64::max);
                let result = match Auxiliary::solve(
                    model,
                    &barred,
                    (objective, largest),
                    cap,
                    (&mut *counters, &mut *verified),
                    clock,
                ) {
                    AuxiliaryOutcome::Found(point) => {
                        let verify_budget = effort::Budget::from_clock(clock);
                        match shift::Interior::verify_with_budget(
                            (model, scaling, state),
                            (&point.duals, point.margins == Margins::Open),
                            objective,
                            (&mut *verified, &mut *projected),
                            verify_budget,
                        )? {
                            shift::VerifyOutcome::Verified(interior) => Ok(*interior),
                            shift::VerifyOutcome::Declined(declined) => Err(declined),
                            shift::VerifyOutcome::BudgetExhausted => {
                                counters.rooted(efforts);
                                for stage in &efforts {
                                    proof::Proof::record_evaluation_clock(
                                        counter::Pass::NONE,
                                        stage,
                                        clock,
                                    );
                                }
                                return Ok(None);
                            }
                        }
                    }
                    AuxiliaryOutcome::Declined => Err(shift::Declined::Unverified),
                    AuxiliaryOutcome::BudgetExhausted => {
                        counters.rooted(efforts);
                        for stage in &efforts {
                            proof::Proof::record_evaluation_clock(
                                counter::Pass::NONE,
                                stage,
                                clock,
                            );
                        }
                        return Ok(None);
                    }
                };
                self.found = Some(CachedInterior {
                    objective: id,
                    result,
                });
            }

            let project_budget = effort::Budget::from_clock(clock)
                .map(|b| b.consume(verified.sub_ticks(counter::Pass::NONE, b.weights())));
            let outcome = match self.found.as_ref().map(|cached| &cached.result) {
                Some(Ok(point)) => {
                    let boxes = state.domain().boxes();
                    let steering = model.column_steering_in_force(boxes);
                    let free: Vec<u32> = (0_u32..)
                        .zip(steering.values())
                        .filter(|(_, steering)| {
                            steering.lower.is_steering() && steering.upper.is_steering()
                        })
                        .map(|(column, _)| column)
                        .collect();
                    match shift::Projection::project(
                        model,
                        (scaled, reduced),
                        &free,
                        &barred,
                        projected,
                        project_budget,
                    ) {
                        Some(reading) => shift::Shift::bound(
                            model,
                            (boxes, state.rows()),
                            &steering,
                            (&reading, common),
                            &point.over(model.rows()),
                            shifted,
                        )
                        .ok_or(shift::Declined::Unshifted),
                        None => Err(shift::Declined::Unprojected),
                    }
                }
                Some(Err(declined)) => Err(*declined),
                None => Err(shift::Declined::Unverified),
            };

            counters.rooted(efforts);
            // Each stage's passes, bookkeeping and exact operations, recorded as the bound's.
            for stage in &efforts {
                proof::Proof::record_evaluation_clock(counter::Pass::NONE, stage, clock);
            }
            diagnostics.shifted(outcome.as_ref().map(|_| ()).map_err(|declined| *declined));
            let Ok((value, shifted)) = outcome else {
                return Ok(None);
            };

            self.last = Some(LastShifted { binding, shifted });
            Ok(Some(value))
        }

        // Drops the last shift's combination: every root request starts with it, whether or not it
        // reaches a reading to shift.
        pub(in crate::session) fn forget(&mut self) {
            self.last = None;
        }

        // The exact multipliers behind the last shift's bound while `binding` is the one it was
        // proved against, each in lowest terms, with the rows the shift moved; none where a value
        // leaves 384 bits. Its work is counted in an effort of its own and never in the engine's.
        pub(in crate::session) fn multipliers(
            &self,
            binding: cert::Binding,
        ) -> Option<(cert::Binding, correction::Correction)> {
            let last = self.last.as_ref()?;
            if last.binding != binding {
                return None;
            }

            Some((last.binding, last.shifted.correction()?))
        }
    }

    // Interior dual point (or refusal) cached for one objective level.
    #[derive(Clone, Debug)]
    struct CachedInterior {
        objective: objective::Id,
        result: Result<shift::Interior, shift::Declined>,
    }

    // Last shifted bound combination paired with the engine state binding it was proved against.
    #[derive(Clone, Debug)]
    struct LastShifted {
        binding: cert::Binding,
        shifted: shift::Shifted,
    }

    // Floating-point dual solution of the auxiliary LP and whether every sign margin opened strictly.
    #[derive(Clone, Debug)]
    struct Point {
        duals: Vec<f64>,
        margins: Margins,
    }

    // Whether every sign-constrained margin variable in the auxiliary LP opened past the floor.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Margins {
        Open,
        Closed,
    }

    // Auxiliary LP model together with the column mapping for row duals and margin variables.
    #[derive(Debug)]
    struct BuiltLp {
        model: model::Model,
        duals: Vec<Option<column::Id>>,
        margins: Vec<Margin>,
    }

    // One auxiliary margin column and its configured upper bound cap.
    #[derive(Clone, Copy, Debug)]
    struct Margin {
        column: column::Id,
        cap: i64,
    }

    // A dual point strictly inside every sign the model's steering sides ask for, found in floating
    // point by an engine of its own over the model's dual: a column y_i per row that may move, boxed
    // at ±2^h around the reading's largest multiplier, one-signed where one side of its row steers;
    // a margin δ_v in [0, m] per sign-constrained dual, a row y_i ≥ δ_i (or −y_i ≥ δ_i) for each
    // such row and a row Σ_i a_ij y_i + δ_j ≤ c_j (or ≥ for a lower steering side) for each column
    // with one steering side, Σ_i a_ij y_i = c_j where both steer; maximising Σ δ_v. A margin of a
    // unit or more on every v makes the point strictly signed with room to spare, which only the
    // exact check afterwards trusts. Duals past 2^46 are sought on a grid 2^s coarser, each side
    // c_j / 2^s rounded so the rows only tighten; an equality rounds, and the projection restores it
    // exactly. A box too tight for the solve, or a try that ran out of its pivots, is tried again 2^6
    // tighter, then looser; a try that ends in numerical trouble is the last, since the next box
    // costs as much and ends so as well. Every try together takes no more than the caller's
    // cap allows.
    #[derive(Clone, Copy, Debug)]
    struct Auxiliary;

    impl Auxiliary {
        // The pivots each try may take per line of its LP, rows and columns together: a dual simplex
        // from the slack basis rarely takes more than a few per line.
        const PIVOTS_PER_LINE: u64 = 16;
        const HEADROOM: i32 = 6;
        const GRID: i32 = 46;
        // Margins as a share of the largest dual or cost, so a margin is felt at any scale.
        const MARGIN_SHARE: f64 = 65_536.0;
        // A margin below this share of its cap counts as one the LP could not open.
        const OPEN: f64 = 1e-9;

        // The point's duals by row in model units, zero on every row in `barred`, and whether every
        // margin came out open; declined where no try ends at an optimum within `cap` pivots in
        // all, or budget-exhausted when the caller's frame clock expires. The tries' pivots and
        // touched entries join `counters`; building each LP is a pass in `effort`.
        fn solve(
            model: &model::Model,
            barred: &[bool],
            (objective, largest): (&[(slot::Var, i64)], f64),
            cap: solve::Pivots,
            (counters, effort): (&mut counter::Counters, &mut effort::Effort),
            clock: &mut clock::DetClock,
        ) -> AuxiliaryOutcome {
            let Ok(column_count) = usize::try_from(model.columns()) else {
                return AuxiliaryOutcome::Declined;
            };
            let mut costs = vec![0_i64; column_count];
            for &(var, cost) in objective {
                if let Some(slot) = costs.get_mut(var.slot()) {
                    *slot = cost;
                }
            }
            let exponent = if largest > 0.0 {
                Auxiliary::ceil_log2(largest).saturating_add(Auxiliary::HEADROOM)
            } else {
                Auxiliary::HEADROOM
            }
            .clamp(4, 90);

            if clock.is_frame_expired()
                || effort::Budget::from_clock(clock)
                    .is_some_and(|b| b.exceeded(counter::Pass::NONE, effort))
            {
                return AuxiliaryOutcome::BudgetExhausted;
            }

            match Tries::new(u64::from(cap.get())).run(|offset, left| {
                if clock.is_frame_expired()
                    || effort::Budget::from_clock(clock)
                        .is_some_and(|b| b.exceeded(counter::Pass::NONE, effort))
                {
                    return TryStep {
                        ending: Ending::Capped,
                        budget_exhausted: true,
                        found: None,
                        taken: 0,
                    };
                }
                effort.scanned(model.pass().count());
                if effort::Budget::from_clock(clock)
                    .is_some_and(|b| b.exceeded(counter::Pass::NONE, effort))
                {
                    return TryStep {
                        ending: Ending::Capped,
                        budget_exhausted: true,
                        found: None,
                        taken: 0,
                    };
                }
                let exponent = exponent.saturating_add(offset).clamp(2, 90);
                let Some(built) = Auxiliary::build(model, barred, &costs, (exponent, largest))
                else {
                    return TryStep {
                        ending: Ending::Unbuilt,
                        budget_exhausted: false,
                        found: None,
                        taken: 0,
                    };
                };
                let lines =
                    u64::from(built.model.rows()).saturating_add(u64::from(built.model.columns()));
                let pivots =
                    u32::try_from(lines.saturating_mul(Auxiliary::PIVOTS_PER_LINE).min(left))
                        .unwrap_or(u32::MAX);
                let mut inner =
                    session::Session::new(Arc::new(built.model), policy::SimplexPolicy::default());
                let solved = inner.solve_with_clock(
                    solve::Request {
                        budget: solve::Budget::new(solve::Pivots::new(pivots)),
                        cutoff: None,
                        bound: solve::Bound::Asked,
                    },
                    None,
                    &mut *clock,
                );
                let ending = Ending::of(&solved);
                let found = match solved {
                    Ok(solve::Outcome::Optimal(view)) => {
                        let unit = (2.0_f64).powi((exponent - Auxiliary::GRID).max(0));
                        let duals: Vec<f64> = built
                            .duals
                            .iter()
                            .map(|column| {
                                column.map_or(0.0, |column| {
                                    view.value(column).unwrap_or(f64::NAN) * unit
                                })
                            })
                            .collect();
                        let open = built.margins.iter().all(|margin| {
                            view.value(margin.column)
                                .is_some_and(|value| value > Auxiliary::OPEN * margin.cap as f64)
                        });
                        Some(Point {
                            duals,
                            margins: if open { Margins::Open } else { Margins::Closed },
                        })
                    }
                    _ => None,
                };
                let taken = inner.counters();
                counters.absorb(taken);
                let budget_exhausted = clock.is_frame_expired()
                    || effort::Budget::from_clock(clock)
                        .is_some_and(|b| b.exceeded(counter::Pass::NONE, effort));
                TryStep {
                    ending,
                    budget_exhausted,
                    found,
                    taken: taken.pivots,
                }
            }) {
                TryOutcome::Found(point) => AuxiliaryOutcome::Found(point),
                TryOutcome::Declined => AuxiliaryOutcome::Declined,
                TryOutcome::BudgetExhausted => AuxiliaryOutcome::BudgetExhausted,
            }
        }

        // The LP for one box exponent: the model, each row's dual column (none where the row may not
        // move), and each margin with its cap.
        fn build(
            model: &model::Model,
            barred: &[bool],
            costs: &[i64],
            (exponent, largest): (i32, f64),
        ) -> Option<BuiltLp> {
            let shift = (exponent - Auxiliary::GRID).max(0);
            let ymax = 1_i64.checked_shl(u32::try_from(exponent - shift).ok()?)?;
            let unit = (2.0_f64).powi(shift);
            let largest_cost = costs
                .iter()
                .map(|cost| cost.unsigned_abs())
                .max()
                .unwrap_or(0);
            let row_margin = ((largest.max(1.0) / unit / Auxiliary::MARGIN_SHARE) as i64).max(1);
            let column_margin =
                ((((largest_cost >> shift) as f64) / Auxiliary::MARGIN_SHARE) as i64).max(1);

            let mut built = builder::Builder::new();
            let mut duals = Vec::new();
            let mut margins = Vec::new();
            for ((_, range), &barred) in model.ranges().iter().zip(barred) {
                if barred {
                    duals.push(None);
                    continue;
                }
                let steering = range.steering();
                let (lower, upper) =
                    match (steering.lower.is_steering(), steering.upper.is_steering()) {
                        (false, true) => (0, ymax),
                        (true, false) => (-ymax, 0),
                        _ => (-ymax, ymax),
                    };
                let open = column::Steering::of(
                    column::SideRole::from_steering(lower < 0),
                    column::SideRole::from_steering(upper > 0),
                );
                let dual = built
                    .steered(column::Bounds::new(lower, upper).ok()?, open)
                    .ok()?;
                duals.push(Some(dual));
                if steering.lower != steering.upper {
                    let margin = built
                        .column(column::Bounds::new(0, row_margin).ok()?)
                        .ok()?;
                    let sign = if steering.upper.is_steering() { 1 } else { -1 };
                    built
                        .row(
                            term::Terms::from_values([(dual, sign), (margin, -1)]).ok()?,
                            row::Range::AtLeast(0),
                        )
                        .ok()?;
                    margins.push(Margin {
                        column: margin,
                        cap: row_margin,
                    });
                }
            }

            let by_column = model.by_column();
            for ((column, steering), &cost) in
                (0_u32..).zip(model.column_steering().values()).zip(costs)
            {
                if !steering.any() {
                    continue;
                }
                let mut terms: Vec<(column::Id, i64)> = by_column
                    .line(column)?
                    .filter_map(|(row, value)| {
                        duals
                            .get(row.slot())
                            .copied()
                            .flatten()
                            .map(|dual| (dual, value))
                    })
                    .collect();
                let range = match (steering.lower.is_steering(), steering.upper.is_steering()) {
                    (true, true) => row::Range::Equal((cost as f64 / unit).round() as i64),
                    (false, true) => {
                        let margin = built
                            .column(column::Bounds::new(0, column_margin).ok()?)
                            .ok()?;
                        terms.push((margin, 1));
                        margins.push(Margin {
                            column: margin,
                            cap: column_margin,
                        });
                        row::Range::AtMost(cost >> shift)
                    }
                    _ => {
                        let margin = built
                            .column(column::Bounds::new(0, column_margin).ok()?)
                            .ok()?;
                        terms.push((margin, -1));
                        margins.push(Margin {
                            column: margin,
                            cap: column_margin,
                        });
                        row::Range::AtLeast(-((-cost) >> shift))
                    }
                };
                if terms.is_empty() {
                    continue;
                }
                built
                    .row(term::Terms::from_values(terms).ok()?, range)
                    .ok()?;
            }

            let objective =
                term::Terms::from_values(margins.iter().map(|margin| (margin.column, -1))).ok()?;
            let (built, _) = built.objective(objective).ok()?;
            Some(BuiltLp {
                model: built.build(),
                duals,
                margins,
            })
        }

        // ⌈log₂ v⌉ of a positive finite value, from its exponent bits and whether any mantissa bit
        // is set.
        fn ceil_log2(value: f64) -> i32 {
            let bits = value.to_bits();
            let biased = i32::try_from((bits >> 52) & 0x7ff).unwrap_or(0);
            let fraction = bits & ((1_u64 << 52) - 1);
            let floor = biased - 1023;
            if fraction == 0 { floor } else { floor + 1 }
        }
    }

    // The box offsets still to try, as powers of two on the first box, and the pivots every try
    // together may still take.
    #[derive(Clone, Copy, Debug)]
    struct Tries {
        left: u64,
    }

    struct TryStep<T> {
        ending: Ending,
        budget_exhausted: bool,
        found: Option<T>,
        taken: u64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum TryOutcome<T> {
        Found(T),
        Declined,
        BudgetExhausted,
    }

    #[derive(Clone, Debug)]
    enum AuxiliaryOutcome {
        Found(Point),
        Declined,
        BudgetExhausted,
    }

    impl Tries {
        // The first box, then 2^6 tighter, then 2^6 looser.
        const OFFSETS: [i32; 3] = [0, -6, 6];

        fn new(pivots: u64) -> Tries {
            Tries { left: pivots }
        }

        // Runs `once` at each box offset in turn with the pivots left, while any are left; `once`
        // gives how its try ended, whether the frame budget expired, what it found and the pivots
        // it took. The first point found is the answer; a budget exhaustion or an end that
        // `Ending::retries` does not name stops the tries immediately.
        fn run<T>(mut self, mut once: impl FnMut(i32, u64) -> TryStep<T>) -> TryOutcome<T> {
            for offset in Tries::OFFSETS {
                if self.left == 0 {
                    break;
                }
                let step = once(offset, self.left);
                self.left = self.left.saturating_sub(step.taken);
                if let Some(found) = step.found {
                    return TryOutcome::Found(found);
                }
                if step.budget_exhausted {
                    return TryOutcome::BudgetExhausted;
                }
                if !step.ending.retries() {
                    return TryOutcome::Declined;
                }
            }
            TryOutcome::Declined
        }
    }

    // How one try of the auxiliary LP ended: at an optimum, in numerical trouble, infeasible within
    // its box, on its pivot cap, with no LP built for its box, or otherwise (an error or a cutoff it
    // never asks for).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Ending {
        Found,
        Numerical,
        Infeasible,
        Capped,
        Unbuilt,
        Failed,
    }

    impl Ending {
        fn of(solved: &Result<solve::Outcome<'_>, solve::Error>) -> Ending {
            match solved {
                Ok(solve::Outcome::Optimal(_)) => Ending::Found,
                Ok(solve::Outcome::Infeasible(_)) => Ending::Infeasible,
                Ok(solve::Outcome::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Budget,
                    ..
                })) => Ending::Capped,
                Ok(solve::Outcome::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Numerical(_),
                    ..
                })) => Ending::Numerical,
                Ok(
                    solve::Outcome::Cutoff(_)
                    | solve::Outcome::Unsolved(solve::Unsolved {
                        cause: solve::Cause::Cancelled,
                        ..
                    }),
                )
                | Err(_) => Ending::Failed,
            }
        }

        // Whether the next box is tried: after a box too tight, a try's cap or a box with no LP. A
        // point found needs no other, and trouble or a failure would only cost the same again.
        fn retries(self) -> bool {
            matches!(self, Ending::Infeasible | Ending::Capped | Ending::Unbuilt)
        }
    }

    #[cfg(test)]
    mod tests {
        use crate::{session, solve};

        fn unsolved(cause: solve::Cause) -> Result<solve::Outcome<'static>, solve::Error> {
            Ok(solve::Outcome::Unsolved(solve::Unsolved {
                cause,
                bound: None,
            }))
        }

        // A try that ends in numerical trouble of any kind is the last one; one capped by its pivots is
        // tried again at the next box; an error stops the tries too.
        #[test]
        fn a_numerical_end_stops_the_tries_and_a_capped_one_does_not() {
            for trouble in [
                solve::Trouble::Singular,
                solve::Trouble::PivotInstability,
                solve::Trouble::Residual,
                solve::Trouble::Cleanup,
                solve::Trouble::Certificate,
                solve::Trouble::Vertex,
                solve::Trouble::Dual,
            ] {
                let ending = super::Ending::of(&unsolved(solve::Cause::Numerical(trouble)));
                assert_eq!(ending, super::Ending::Numerical);
                assert!(!ending.retries());
            }

            let capped = super::Ending::of(&unsolved(solve::Cause::Budget));
            assert_eq!(capped, super::Ending::Capped);
            assert!(capped.retries());

            let failed =
                super::Ending::of(&Err(solve::Error::Invariant(session::InvariantError {
                    at: "test",
                })));
            assert_eq!(failed, super::Ending::Failed);
            assert!(!failed.retries());
        }

        // Only a box too tight, a cap or a box with no LP built leaves the next box something to find;
        // a point found ends the tries.
        #[test]
        fn only_a_box_or_cap_end_tries_the_next_box() {
            let retried: Vec<super::Ending> = [
                super::Ending::Found,
                super::Ending::Numerical,
                super::Ending::Infeasible,
                super::Ending::Capped,
                super::Ending::Unbuilt,
                super::Ending::Failed,
            ]
            .into_iter()
            .filter(|ending| ending.retries())
            .collect();
            assert_eq!(
                retried,
                [
                    super::Ending::Infeasible,
                    super::Ending::Capped,
                    super::Ending::Unbuilt,
                ]
            );
        }

        // Runs the tries over `endings` in turn, each taking `taken` pivots and finding a point only
        // where it ends `Found`; gives the answer and the offsets and allowances each try saw.
        fn run(
            pivots: u64,
            endings: &[super::Ending],
            taken: u64,
        ) -> (Option<i32>, Vec<(i32, u64)>) {
            let mut seen = Vec::new();
            let mut next = endings.iter();
            let found = match super::Tries::new(pivots).run(|offset, left| {
                seen.push((offset, left));
                let ending = *next.next().unwrap();
                super::TryStep {
                    ending,
                    budget_exhausted: false,
                    found: (ending == super::Ending::Found).then_some(offset),
                    taken,
                }
            }) {
                super::TryOutcome::Found(offset) => Some(offset),
                super::TryOutcome::Declined | super::TryOutcome::BudgetExhausted => None,
            };
            (found, seen)
        }

        // A first try that ends in numerical trouble is the only one: no second box is solved.
        #[test]
        fn a_numerical_end_is_the_last_try() {
            let (found, seen) = run(
                100,
                &[
                    super::Ending::Numerical,
                    super::Ending::Found,
                    super::Ending::Found,
                ],
                10,
            );
            assert_eq!(found, None);
            assert_eq!(seen, [(0, 100)]);
            let (found, seen) = run(
                100,
                &[
                    super::Ending::Capped,
                    super::Ending::Numerical,
                    super::Ending::Found,
                ],
                10,
            );
            assert_eq!(found, None);
            assert_eq!(seen, [(0, 100), (-6, 90)]);
            let (found, seen) = run(100, &[super::Ending::Failed, super::Ending::Found], 10);
            assert_eq!(found, None);
            assert_eq!(seen, [(0, 100)]);
        }

        // A box too tight, a cap or a box with no LP tries the next box, tighter then looser, under
        // what the earlier tries left of the allowance; a point found ends the tries.
        #[test]
        fn a_box_or_cap_end_tries_the_next_box_within_the_pivots_left() {
            let (found, seen) = run(
                100,
                &[
                    super::Ending::Infeasible,
                    super::Ending::Unbuilt,
                    super::Ending::Found,
                ],
                10,
            );
            assert_eq!(found, Some(6));
            assert_eq!(seen, [(0, 100), (-6, 90), (6, 80)]);
            let (found, seen) = run(100, &[super::Ending::Found], 10);
            assert_eq!(found, Some(0));
            assert_eq!(seen, [(0, 100)]);
            let (found, seen) = run(
                15,
                &[
                    super::Ending::Capped,
                    super::Ending::Capped,
                    super::Ending::Found,
                ],
                10,
            );
            assert_eq!(found, None);
            assert_eq!(seen, [(0, 15), (-6, 5)]);
            let (found, seen) = run(0, &[super::Ending::Found], 10);
            assert_eq!(found, None);
            assert!(seen.is_empty());
        }

        #[test]
        fn tries_run_stops_immediately_on_budget_exhaustion() {
            for ending in [
                super::Ending::Capped,
                super::Ending::Infeasible,
                super::Ending::Unbuilt,
            ] {
                let mut seen = Vec::new();
                let outcome = super::Tries::new(100).run(|offset, left| {
                    seen.push((offset, left));
                    super::TryStep {
                        ending,
                        budget_exhausted: true,
                        found: None::<i32>,
                        taken: 10,
                    }
                });
                assert_eq!(outcome, super::TryOutcome::BudgetExhausted);
                assert_eq!(seen, [(0, 100)]);
            }
        }
    }
}
