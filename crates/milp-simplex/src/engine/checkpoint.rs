//! Save and restore basis snapshots, a single hot-start slot, and post-error engine renewal, because branch-and-bound tree navigation needs basis jumps, factor reuse, and sound recovery without losing engine identity or trail marks.

use crate::bound::proof;
use crate::engine::{self, basis, hold, run, trail};
use crate::{dual, state};

impl engine::Engine {
    /// Captures a 2-bit-per-variable [`basis::Snapshot`] of the current basis, optionally
    /// keeping dual steepest-edge weights according to `weights`.
    pub fn basis(&self, weights: basis::Weights) -> basis::Snapshot {
        basis::Snapshot::capture(
            self.model(),
            self.state.partition(),
            self.dual.pricing(),
            weights,
        )
    }

    /// Installs `snapshot` as the engine's basis and rebuilds its LU factorization (charging the
    /// work to the next solve).
    ///
    /// Fails with [`basis::Error::Foreign`] if the snapshot belongs to an unrelated model lineage,
    /// or [`basis::Error::Rows`] if it has more rows than this engine.
    pub fn load(&mut self, snapshot: &basis::Snapshot) -> Result<(), basis::Error> {
        let partition = snapshot.partition(self.spec.problem.model())?;

        self.history.continuation = run::Continuation::Fresh;
        self.dual.conclude(dual::Optimum::Lost);
        self.state.placement().restore(partition)?;
        self.dual.load(
            &mut self.state,
            self.spec.problem.scaling(),
            &mut self.stats.counters,
            snapshot.weights(),
        )?;
        self.tally();
        Ok(())
    }

    /// Restores the engine to a sound state after an error (such as [`solve::Error`](crate::solve::Error)),
    /// keeping only caller-set boxes, ranges, deactivated rows, and active objective, unwinding to
    /// `mark`, and loading `snapshot`.
    ///
    /// Preserves engine identity, trail marks at or before `mark`, row-set version, model,
    /// settings, counters, and diagnostics while invalidating any held hot start. Fails with
    /// [`RenewError`](engine::RenewError) if `mark` or `snapshot` is invalid.
    pub fn renew(
        &mut self,
        mark: trail::Mark,
        snapshot: &basis::Snapshot,
    ) -> Result<(), engine::RenewError> {
        self.tally();
        let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());
        let state = state::State::renewed(model, scaling, &self.state)?;

        self.proofs.proof.forget(&mut self.stats.counters);
        let path = self.stats.diagnostics.trace.path;
        self.stats.diagnostics.absorb(&self.proofs.proof.tallied());
        self.stats.diagnostics.trace.path = path;
        self.state = state;
        self.dual = dual::Dual::new(scaling, self.spec.settings);
        self.proofs.proof = proof::Proof::new(model.rows(), model.columns());
        self.history.hot.forget();
        self.history.continuation = run::Continuation::Fresh;
        self.undo(mark)?;
        self.load(snapshot)?;
        Ok(())
    }

    /// Saves the current basis, factorization, pricing weights, and state into the engine's single
    /// hot-start slot, invalidating any earlier [`hold::Hold`].
    pub fn hold(&mut self) -> hold::Hold {
        self.history
            .hot
            .hold(self.history.trail.mark(), &self.state, &self.dual)
    }

    /// Restores the state saved in `hold`, avoiding refactorization when returning to a held node.
    ///
    /// Fails with [`hold::Error::Foreign`] if `hold` came from another engine, or
    /// [`hold::Error::Stale`] if the hold was overwritten or cleared (by another hold,
    /// [`Engine::renew`](engine::Engine::renew), or a row-set change) or if the engine's trail is
    /// not currently standing at the hold's mark.
    pub fn resume(&mut self, hold: &hold::Hold) -> Result<(), hold::Error> {
        let saved = self.history.hot.resume(*hold, &self.history.trail)?;

        self.history.continuation = run::Continuation::Fresh;
        self.state.resume(saved.state())?;
        self.dual.resume(saved.dual());
        Ok(())
    }
}
