//! Expose solving, read-only optimal tableau and iterate views, and proof-binding confirmation on the engine, because callers inspect optima and verify certificates only while the engine's state matches the binding.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::bound::proof;
use crate::engine::{self, run};
use crate::{certificate, dual, iterate, outcome, solution, solve, state, tableau};

impl engine::Engine {
    /// Confirms that `binding` matches this engine's current trail position and row-set version.
    ///
    /// Fails with [`certificate::ConfirmationError::Stale`] if the proof was created by another engine or
    /// before any box, objective, or row-set change.
    pub fn confirm(
        &self,
        binding: certificate::Binding,
    ) -> Result<(), certificate::ConfirmationError> {
        let mark = binding.mark();
        if self.history.trail.owns(mark)
            && self.history.trail.at(mark)
            && binding.version() == self.history.version
        {
            return Ok(());
        }

        Err(certificate::ConfirmationError::Stale)
    }

    /// Confirms `farkas`'s state binding and re-verifies its exact Farkas infeasibility proof
    /// against the engine's current boxes and rows.
    ///
    /// Fails with [`certificate::ConfirmationError::Stale`] if `farkas` is no longer bound to this engine's
    /// current state.
    pub fn verify(
        &self,
        farkas: &certificate::Farkas,
    ) -> Result<bool, certificate::ConfirmationError> {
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
    /// If the previous call stopped with [`outcome::Cause::Budget`] and no state-mutating method
    /// ran in between, the solve continues from where it stopped. Numerical difficulty returns
    /// `Ok(outcome::Outcome::Unsolved(_))`; `Err(solve::Error)` indicates an internal invariant
    /// violation, after which only [`Engine::renew`](engine::Engine::renew) restores a sound
    /// iterate.
    pub fn solve(&mut self, request: solve::Request) -> Result<outcome::Outcome<'_>, solve::Error> {
        self.solve_with_cancel(request, None)
    }

    /// Solves the active LP under `request` while cooperatively polling `cancel`.
    ///
    /// When `cancel` is observed as `true` (with relaxed ordering) before or during factorization
    /// or pivoting, the solve stops promptly with [`outcome::Outcome::Unsolved`] carrying
    /// [`outcome::Cause::Cancelled`] and `bound: None`. Any partial LU factorization is marked
    /// unfactored and continuation is reset to fresh so a subsequent uncancelled
    /// [`Engine::solve`](engine::Engine::solve) refactorizes from the current basis and converges
    /// cleanly.
    pub fn solve_with_cancel(
        &mut self,
        request: solve::Request,
        cancel: Option<&AtomicBool>,
    ) -> Result<outcome::Outcome<'_>, solve::Error> {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            self.history.continuation = run::Continuation::Fresh;
            self.dual.conclude(dual::Optimum::Lost);
            self.proofs.proof.unbind();
            return Ok(outcome::Outcome::Unsolved(outcome::Unsolved {
                cause: outcome::Cause::Cancelled,
                bound: None,
            }));
        }

        let (start_basis, before_pivots) = (self.dual.start_basis(), self.stats.counters.pivots);
        let fresh = self.history.continuation == run::Continuation::Fresh;
        let mut ended = self.run_once(request, cancel);

        let cancelled_pre_pivot = self.stats.counters.pivots == before_pivots
            && matches!(
                ended,
                Ok(run::Ended::Unsolved(outcome::Unsolved {
                    cause: outcome::Cause::Cancelled,
                    ..
                }))
            );
        if !cancelled_pre_pivot {
            self.dual.clear_start_basis();
        }

        // A crashed starting basis that fails LU factorization/residual before any pivot falls back
        // once to the all-logical slack basis while preserving caller boxes and active objective.
        if start_basis == dual::session::StartBasis::Crashed
            && fresh
            && self.stats.counters.pivots == before_pivots
            && matches!(
                ended,
                Ok(run::Ended::Unsolved(outcome::Unsolved {
                    cause: outcome::Cause::Numerical(
                        outcome::Trouble::Singular | outcome::Trouble::Residual
                    ),
                    ..
                }))
            )
        {
            self.tally();
            let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());
            let renewed = state::State::renewed(model, scaling, &self.state)?;
            self.proofs.proof.forget(&mut self.stats.counters);
            let path = self.stats.diagnostics.trace.path;
            self.stats.diagnostics.absorb(&self.proofs.proof.tallied());
            self.stats.diagnostics.trace.path = path;
            self.state = renewed;
            self.dual = dual::Dual::new(scaling, self.spec.settings);
            self.proofs.proof = proof::Proof::new(model.rows(), model.columns());
            self.history.hot.forget();
            self.history.continuation = run::Continuation::Fresh;
            ended = self.run_once(request, cancel);
        }

        self.history.continuation = ended
            .as_ref()
            .map_or(run::Continuation::Fresh, run::Continuation::after);
        self.dual.conclude(match ended {
            Ok(run::Ended::Optimal) => dual::Optimum::Factored,
            Ok(run::Ended::Unsolved(outcome::Unsolved {
                cause: outcome::Cause::Budget,
                ..
            })) => dual::Optimum::Stopped,
            Ok(run::Ended::Unsolved(outcome::Unsolved {
                cause: outcome::Cause::Cancelled,
                ..
            })) => dual::Optimum::Lost,
            Ok(run::Ended::Unsolved(_)) => dual::Optimum::Troubled,
            _ => dual::Optimum::Lost,
        });
        let ended = ended?;
        self.tally();

        Ok(match ended {
            run::Ended::Optimal => outcome::Outcome::Optimal(solution::View::new(self)),
            run::Ended::Infeasible(farkas) => outcome::Outcome::Infeasible(farkas),
            run::Ended::Cutoff(bound) => outcome::Outcome::Cutoff(bound),
            run::Ended::Unsolved(unsolved) => outcome::Outcome::Unsolved(unsolved),
        })
    }

    fn run_once(
        &mut self,
        request: solve::Request,
        cancel: Option<&AtomicBool>,
    ) -> Result<run::Ended, solve::Error> {
        let run = run::Run::new(
            &self.spec.problem,
            &mut self.state,
            &mut self.dual,
            &mut self.proofs.proof,
            &mut self.stats.counters,
            certificate::Binding::new(self.history.trail.mark(), self.history.version),
        );

        run.solve(request, self.history.continuation, cancel)
    }

    /// Borrows a read-only [`tableau::Tableau`] over the last verified optimum's basis and factor,
    /// or returns `None` if the last solve did not end optimal or state has changed since.
    pub fn tableau(&mut self) -> Option<tableau::Tableau<'_>> {
        let identity = self.history.trail.engine();

        (self.dual.optimum() == dual::Optimum::Factored)
            .then(|| tableau::Tableau::new(identity, self))
    }

    /// Borrows a read-only floating-point [`iterate::Iterate`] over the last optimal or
    /// budget-stopped solve's iterate while unchanged, or returns `None` otherwise.
    ///
    /// Reading through the returned view charges no work and does not disturb continuation.
    pub fn iterate(&self) -> Option<iterate::Iterate<'_>> {
        matches!(
            self.dual.optimum(),
            dual::Optimum::Factored | dual::Optimum::Stopped
        )
        .then(|| iterate::Iterate::new(self))
    }
}
