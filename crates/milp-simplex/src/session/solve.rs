//! LP solve entrypoints, certified bound/proof confirmation, chunked continuation control, and root interior shifts.

use milp_core::clock;

use crate::basis as shared_basis;
use crate::bound::{self, correction, evaluation, proof};
use crate::cert;
use crate::model::row;
use crate::session::{driver, race};
use crate::solve::{self, solution, tableau};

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
            &self.body.state,
            farkas.multipliers(),
        )?)
    }

    /// Confirms `cutoff`'s state binding and re-verifies its exact cutoff proof against the
    /// engine's current boxes, objective, and rows.
    ///
    /// Fails with [`cert::ConfirmationError::Stale`] if `cutoff` is no longer bound to this
    /// engine's current state.
    pub fn verify_cutoff(&self, cutoff: &cert::Cutoff) -> Result<bool, cert::ConfirmationError> {
        self.confirm(cutoff.binding())?;

        Ok(proof::Verification::cutoff(
            self.model(),
            &self.body.state,
            cutoff,
        )?)
    }

    /// Confirms `proved`'s state binding and re-verifies its exact dual bound against the engine's
    /// current boxes, objective, and rows.
    ///
    /// Fails with [`cert::ConfirmationError::Stale`] if `proved` is no longer bound to this
    /// engine's current state.
    pub fn verify_bound(&self, proved: &cert::DualBound) -> Result<bool, cert::ConfirmationError> {
        self.confirm(proved.binding())?;

        Ok(proof::Verification::dual_bound(
            self.model(),
            &self.body.state,
            proved,
        )?)
    }

    /// Solves the active LP under `request` (pivot budget, optional exact cutoff, and unsolved
    /// bound policy).
    ///
    /// If the previous call stopped with [`solve::Cause::Budget`] and no state-mutating method
    /// ran in between, the solve continues from where it stopped. Numerical difficulty returns
    /// `Ok(solve::Outcome::Unsolved(_))`; `Err(solve::Error)` indicates an internal invariant
    /// violation, after which only [`Session::renew`](crate::session::Session::renew) restores a sound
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

        cert.verify_with_clock(
            clock,
            cert.binding(),
            self.model(),
            self.scaling(),
            &self.body.state,
        )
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
            &self.body.state,
            farkas.multipliers(),
            clock,
        )?)
    }

    /// Solves the active LP under `request` while cooperatively polling `cancel`.
    ///
    /// When `cancel` is observed as cancelled before or during factorization
    /// or pivoting, the solve stops promptly with [`solve::Outcome::Unsolved`] carrying
    /// [`solve::Cause::Cancelled`] and `bound: None`. Any partial LU factorization is marked
    /// unfactored and continuation is reset to fresh so a subsequent uncancelled
    /// [`Session::solve`](crate::session::Session::solve) refactorizes from the current basis and converges
    /// cleanly.
    pub fn solve_with_cancel(
        &mut self,
        request: solve::Request,
        cancel: Option<&clock::CancelToken>,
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
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<solve::Outcome<'_>, solve::Error> {
        if let Some(err) = self.body.fault {
            return Err(solve::Error::Invariant(err));
        }
        match race::Race::enter(self, &request) {
            Some(race) => race.drive(self, request, cancel, clock),
            None => driver::SolveDriver::drive(self, request, cancel, clock),
        }
    }

    /// Borrows a read-only [`tableau::Tableau`] over the last verified optimum's basis and factor,
    /// or returns `None` if the last solve did not end optimal or state has changed since.
    pub fn tableau(&mut self) -> Option<tableau::Tableau<'_>> {
        let identity = self.history.trail.engine();

        (self.last_optimum() == shared_basis::Optimum::Factored)
            .then(|| tableau::Tableau::new(identity, self))
    }

    /// Borrows a read-only floating-point [`solution::Iterate`] over the last optimal or
    /// budget-stopped solve's iterate while unchanged, or returns `None` otherwise.
    ///
    /// Reading through the returned view charges no work and does not disturb continuation.
    pub fn iterate(&self) -> Option<solution::Iterate<'_>> {
        matches!(
            self.last_optimum(),
            shared_basis::Optimum::Factored | shared_basis::Optimum::Stopped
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

    /// Exact safe dual lower bound already proved for the stopped iterate of the most recent
    /// [`solve::Outcome::Unsolved`] solve while unchanged, or `None` if there is none.
    ///
    /// Evaluates nothing, so [`Session::bound`](crate::session::Session::bound) may give a better
    /// one.
    pub fn held_bound(&self) -> Option<bound::Safe> {
        if !matches!(
            self.last_optimum(),
            shared_basis::Optimum::Stopped | shared_basis::Optimum::Troubled
        ) {
            return None;
        }
        let binding = self.binding();

        self.last_held(binding)
            .map(|value| bound::Safe::new(value, binding))
    }

    fn bound_with_policy(
        &mut self,
        correction: evaluation::CorrectionPolicy,
        clock: &mut clock::DetClock,
    ) -> Result<Option<bound::Safe>, solve::Error> {
        if !matches!(
            self.last_optimum(),
            shared_basis::Optimum::Stopped | shared_basis::Optimum::Troubled
        ) {
            return Ok(None);
        }

        let binding = cert::Binding::new(self.history.trail.mark(), self.history.version);
        let current = self.proofs.proof.current_with_clock(
            (self.spec.problem.model(), &self.body.scaling),
            &self.body.state,
            binding,
            &mut self.stats.counters,
            correction,
            clock,
        )?;
        let (value, held) = shared_basis::unscaled::Held::better(current, self.last_held(binding));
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
    /// operations are counted in [`Session::counters`](crate::session::Session::counters). Resets any
    /// previously stored [`Session::root_multipliers`](crate::session::Session::root_multipliers) at the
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
        let (model, scaling) = (self.spec.problem.model(), &self.body.scaling);
        let evaluated = match self.last_optimum() {
            shared_basis::Optimum::Factored => self.proofs.proof.optimum_with_clock(
                model,
                scaling,
                &self.body.state,
                evaluation::CorrectionPolicy::Allow,
                clock,
            )?,
            shared_basis::Optimum::Stopped | shared_basis::Optimum::Troubled => {
                self.proofs.proof.last(binding)
            }
            shared_basis::Optimum::Lost => None,
        };
        let Some(evaluated) = evaluated else {
            return Ok(None);
        };

        let value = self.proofs.root.bound(
            evaluated,
            (model, scaling, &self.body.state),
            (cap, binding),
            (&mut self.stats.counters, &mut self.stats.diagnostics),
            clock,
        )?;
        Ok(value.map(|value| bound::Safe::new(value, binding)))
    }

    /// Returns the exact non-dyadic row multipliers behind the bound returned by the last
    /// [`Session::root_bound`](crate::session::Session::root_bound) call, paired with its
    /// [`cert::Binding`].
    ///
    /// Built lazily on demand without adding to engine counters. Returns `None` if the last
    /// [`Session::root_bound`](crate::session::Session::root_bound) returned no bound, if engine state
    /// changed since, or if any multiplier exceeds 384-bit [`milp_exact::value::Value`] limits.
    pub fn root_multipliers(&self) -> Option<(cert::Binding, correction::Correction)> {
        self.proofs.root.multipliers(self.binding())
    }

    /// Captures the exact bound inputs of the most recent
    /// [`solve::Outcome::Unsolved`] iterate relative to
    /// anchor mark `since` for later evaluation by
    /// [`Session::evaluate_deferred`](crate::session::Session::evaluate_deferred).
    ///
    /// Counts the bound pass immediately while deferring exact arithmetic (and overflow counting)
    /// until evaluation. Returns `Ok(None)` if the last solve did not stop short of an optimum.
    pub fn defer_bound(
        &mut self,
        since: super::trail::Mark,
    ) -> Result<Option<bound::deferred::Deferred>, solve::Error> {
        if !matches!(
            self.last_optimum(),
            shared_basis::Optimum::Stopped | shared_basis::Optimum::Troubled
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
    /// [`Session::defer_bound`](crate::session::Session::defer_bound), reproducing eager exact evaluation
    /// bit for bit.
    ///
    /// Requires the engine to stand at the capture's anchor mark with the same row-set version and
    /// active objective; otherwise fails with [`solve::Error::Invariant`].
    pub fn evaluate_deferred(
        &mut self,
        deferred: &bound::deferred::Deferred,
    ) -> Result<Option<bound::Safe>, solve::Error> {
        let (reading, effort) = deferred.evaluate(
            (self.spec.problem.model(), &self.body.scaling),
            &self.body.state,
            &self.history.trail,
            self.history.version,
        )?;
        self.stats.counters.read(reading);
        self.stats.counters.corrected(effort);
        self.stats.diagnostics.read(reading);

        let (value, _) = shared_basis::unscaled::Held::better(reading.value(), deferred.held());
        Ok(value.map(|value| bound::Safe::new(value, deferred.binding())))
    }

    /// Returns the non-zero dyadic row multipliers behind the most recent stopped-solve bound,
    /// [`Session::bound`](crate::session::Session::bound), or cutoff bound, paired with its
    /// [`cert::Binding`].
    ///
    /// Returns `None` if no such uncorrected dyadic bound is current (for example, if a correction
    /// or held retry bound won, or rows were deactivated/reactivated since).
    pub fn multipliers(&self) -> Option<(cert::Binding, &[(row::Id, bound::Multiplier)])> {
        self.proofs.proof.current_multipliers()
    }

    /// Returns the exact dual proof behind the last solve's [`solve::Outcome::Cutoff`].
    ///
    /// Copied on demand from the multipliers the solve already verified, charging no work. Returns
    /// `None` if the last solve ended otherwise, if the engine no longer stands at its boxes,
    /// objective, and rows, if a hold was resumed since, or if the bound needed a free-column
    /// correction, whose multipliers are not dyadic (use
    /// [`Session::correction`](crate::session::Session::correction)).
    pub fn cutoff_certificate(&self) -> Option<cert::Cutoff> {
        // A race paused past its simplex arm's cutoff has not ended on it yet.
        if self.history.continuation == driver::Continuation::Continuing {
            return None;
        }

        self.proofs.proof.cutoff(&self.body.state, self.binding())
    }

    /// Returns the exact dual proof behind the safe bound read from the standing optimum, pairing
    /// [`solution::View::safe_multipliers`] with their bound and objective once the view is gone.
    ///
    /// Copied on demand from the multipliers that reading already evaluated, charging no work.
    /// Returns `None` if the engine no longer stands at an optimum, if no view read its bound since
    /// the solve or the resumed hold that reached it, or if the bound needed a free-column
    /// correction, whose multipliers are not dyadic. Weak duality needs no primal point, so an
    /// optimum in [`solution::VertexConfirmation::Doubted`] has one too.
    pub fn bound_certificate(&self) -> Result<Option<cert::DualBound>, super::InvariantError> {
        if !self.is_optimal() {
            return Ok(None);
        }

        self.proofs
            .proof
            .optimum_bound(&self.body.state, self.binding())
    }

    /// Returns the 384-bit corrected multipliers behind the most recent stopped-solve bound,
    /// [`Session::bound`](crate::session::Session::bound), or cutoff bound, paired with its
    /// [`cert::Binding`].
    ///
    /// Returns `None` for uncorrected dyadic bounds (use
    /// [`Session::multipliers`](crate::session::Session::multipliers)) or wide-pass bounds whose parts
    /// exceeded 384 bits (use [`Session::wide_correction`](crate::session::Session::wide_correction)).
    pub fn correction(&self) -> Option<(cert::Binding, &correction::Correction)> {
        self.proofs.proof.current_correction()
    }

    /// Returns the multi-limb exact multipliers behind the most recent stopped-solve bound,
    /// [`Session::bound`](crate::session::Session::bound), or cutoff bound when the wide correction pass
    /// succeeded and [`Session::correction`](crate::session::Session::correction) is `None`.
    ///
    /// Built lazily on demand without adding to engine counters.
    pub fn wide_correction(&self) -> Option<(cert::Binding, bound::listing::Listing)> {
        let (binding, widened) = self.proofs.proof.current_widened()?;
        Some((binding, widened.listing()?))
    }

    /// Evaluates an exact safe dual lower bound from caller-supplied floating-point row duals
    /// against the engine's current boxes and rows.
    ///
    /// Returns `None` if exact evaluation overflows or relies on a steering side without a valid
    /// correction. Any free-column correction work performed is recorded in
    /// [`Session::counters`](crate::session::Session::counters).
    pub fn safe_bound(
        &mut self,
        duals: impl IntoIterator<Item = (row::Id, f64)>,
    ) -> Option<bound::Safe> {
        self.safe_bound_corrected(duals).map(|(safe, _)| safe)
    }

    /// Like [`Session::safe_bound`](crate::session::Session::safe_bound), also returning the
    /// [`correction::Correction`] multipliers whenever a free-column correction yields multipliers
    /// representable as 384-bit [`milp_exact::value::Value`]s (`None` for uncorrected bounds,
    /// wide-floored bounds, or wide-pass bounds whose multipliers exceed 384 bits).
    pub fn safe_bound_corrected(
        &mut self,
        duals: impl IntoIterator<Item = (row::Id, f64)>,
    ) -> Option<(bound::Safe, Option<correction::Correction>)> {
        let bound = proof::Proof::duals(
            self.spec.problem.model(),
            &self.body.scaling,
            &self.body.state,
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
            shared_basis::Optimum::Stopped | shared_basis::Optimum::Troubled => {
                self.last_held(binding)
            }
            shared_basis::Optimum::Factored | shared_basis::Optimum::Lost => None,
        };
        bound::deferred::Deferred::capture(
            (self.spec.problem.model(), &self.body.scaling),
            &self.body.state,
            &self.history.trail,
            since,
            (binding, held),
        )
    }
}
