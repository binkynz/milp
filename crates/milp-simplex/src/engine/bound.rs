//! Exact safe dual bounds, free-column multiplier correction, and root interior dual shifts, beside deferred bound evaluation.
//!
//! # References
//!
//! - Arnold Neumaier, Oleg Shcherbina (2004). Safe bounds in linear and mixed-integer linear programming. Mathematical Programming 99(2):283-296.
//! - Daniel E. Steffy, Kati Wolter (2013). Valid linear programming bounds for exact mixed-integer programming. INFORMS Journal on Computing 25(2):271-284.

use crate::bound::{self, correction, deferred, listing, proof};
use crate::{certificate, dual, engine, invariant, row, solve, trail};

impl engine::Engine {
    /// Evaluates the exact safe dual lower bound at the stopped iterate of the most recent
    /// [`outcome::Outcome::Unsolved`](crate::outcome::Outcome::Unsolved) solve while unchanged.
    ///
    /// Returns `Ok(None)` if the last solve did not stop short of an optimum, if state changed
    /// since, or if exact evaluation overflows or cannot avoid a steering side. Charges its pass
    /// and any correction work to the engine's counters.
    pub fn bound(&mut self) -> Result<Option<bound::Safe>, solve::Error> {
        if !matches!(
            self.dual.optimum(),
            dual::Optimum::Stopped | dual::Optimum::Troubled
        ) {
            return Ok(None);
        }

        let binding = certificate::Binding::new(self.history.trail.mark(), self.history.version);
        let current = self.proofs.proof.current(
            self.spec.problem.model(),
            self.spec.problem.scaling(),
            &self.state,
            binding,
            &mut self.stats.counters,
        )?;
        let (value, held) = dual::retry::Held::better(current, self.dual.held(binding));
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
    /// operations are counted in [`Engine::counters`](engine::Engine::counters). Resets any
    /// previously stored [`Engine::root_multipliers`](engine::Engine::root_multipliers) at the
    /// start of each call.
    pub fn root_bound(&mut self, cap: solve::Pivots) -> Result<Option<bound::Safe>, solve::Error> {
        self.proofs.root.forget();
        let binding = self.binding();
        let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());
        let evaluated = match self.dual.optimum() {
            dual::Optimum::Factored => self.proofs.proof.optimum(model, scaling, &self.state)?,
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
        )?;
        Ok(value.map(|value| bound::Safe::new(value, binding)))
    }

    /// Returns the exact non-dyadic row multipliers behind the bound returned by the last
    /// [`Engine::root_bound`](engine::Engine::root_bound) call, paired with its
    /// [`certificate::Binding`].
    ///
    /// Built lazily on demand without adding to engine counters. Returns `None` if the last
    /// [`Engine::root_bound`](engine::Engine::root_bound) returned no bound, if engine state
    /// changed since, or if any multiplier exceeds 384-bit [`milp_exact::value::Value`] limits.
    pub fn root_multipliers(&self) -> Option<(certificate::Binding, correction::Correction)> {
        self.proofs.root.multipliers(self.binding())
    }

    /// Captures the exact bound inputs of the most recent
    /// [`outcome::Outcome::Unsolved`](crate::outcome::Outcome::Unsolved) iterate relative to
    /// anchor mark `since` for later evaluation by
    /// [`Engine::evaluate_deferred`](engine::Engine::evaluate_deferred).
    ///
    /// Counts the bound pass immediately while deferring exact arithmetic (and overflow counting)
    /// until evaluation. Returns `Ok(None)` if the last solve did not stop short of an optimum.
    pub fn defer_bound(
        &mut self,
        since: trail::Mark,
    ) -> Result<Option<deferred::Deferred>, solve::Error> {
        if !matches!(
            self.dual.optimum(),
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

    /// Evaluates a [`deferred::Deferred`] bound captured by
    /// [`solution::View::defer`](crate::solution::View::defer) or
    /// [`Engine::defer_bound`](engine::Engine::defer_bound), reproducing eager exact evaluation
    /// bit for bit.
    ///
    /// Requires the engine to stand at the capture's anchor mark with the same row-set version and
    /// active objective; otherwise fails with [`solve::Error::Invariant`].
    pub fn evaluate_deferred(
        &mut self,
        deferred: &deferred::Deferred,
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

        let (value, _) = dual::retry::Held::better(reading.value(), deferred.held());
        Ok(value.map(|value| bound::Safe::new(value, deferred.binding())))
    }

    /// Returns the non-zero dyadic row multipliers behind the most recent stopped-solve bound,
    /// [`Engine::bound`](engine::Engine::bound), or cutoff bound, paired with its
    /// [`certificate::Binding`].
    ///
    /// Returns `None` if no such uncorrected dyadic bound is current (for example, if a correction
    /// or held retry bound won, or rows were deactivated/reactivated since).
    pub fn multipliers(&self) -> Option<(certificate::Binding, &[(row::Id, bound::Multiplier)])> {
        self.proofs.proof.current_multipliers()
    }

    /// Returns the 384-bit corrected multipliers behind the most recent stopped-solve bound,
    /// [`Engine::bound`](engine::Engine::bound), or cutoff bound, paired with its
    /// [`certificate::Binding`].
    ///
    /// Returns `None` for uncorrected dyadic bounds (use
    /// [`Engine::multipliers`](engine::Engine::multipliers)) or wide-pass bounds whose parts
    /// exceeded 384 bits (use [`Engine::wide_correction`](engine::Engine::wide_correction)).
    pub fn correction(&self) -> Option<(certificate::Binding, &correction::Correction)> {
        self.proofs.proof.current_correction()
    }

    /// Returns the multi-limb exact multipliers behind the most recent stopped-solve bound,
    /// [`Engine::bound`](engine::Engine::bound), or cutoff bound when the wide correction pass
    /// succeeded and [`Engine::correction`](engine::Engine::correction) is `None`.
    ///
    /// Built lazily on demand without adding to engine counters.
    pub fn wide_correction(&self) -> Option<(certificate::Binding, listing::Listing)> {
        let (binding, widened) = self.proofs.proof.current_widened()?;
        Some((binding, widened.listing()?))
    }

    /// Evaluates an exact safe dual lower bound from caller-supplied floating-point row duals
    /// against the engine's current boxes and rows.
    ///
    /// Returns `None` if exact evaluation overflows or relies on a steering side without a valid
    /// correction. Any free-column correction work performed is recorded in
    /// [`Engine::counters`](engine::Engine::counters).
    pub fn safe_bound(
        &mut self,
        duals: impl IntoIterator<Item = (row::Id, f64)>,
    ) -> Option<bound::Safe> {
        self.safe_bound_corrected(duals).map(|(safe, _)| safe)
    }

    /// Like [`Engine::safe_bound`](engine::Engine::safe_bound), also returning the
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
        since: trail::Mark,
    ) -> Result<deferred::Deferred, invariant::Error> {
        let binding = self.binding();
        let held = match self.dual.optimum() {
            dual::Optimum::Stopped | dual::Optimum::Troubled => self.dual.held(binding),
            dual::Optimum::Factored | dual::Optimum::Lost => None,
        };
        deferred::Deferred::capture(
            (self.spec.problem.model(), self.spec.problem.scaling()),
            &self.state,
            &self.history.trail,
            since,
            (binding, held),
        )
    }
}
