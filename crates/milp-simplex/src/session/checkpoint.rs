//! Save and restore basis snapshots, a single hot-start slot, and post-error engine renewal, because branch-and-bound tree navigation needs basis jumps, factor reuse, and sound recovery without losing engine identity or trail marks.

use crate::basis as shared_basis;
use crate::bound::proof;
use crate::policy;
use crate::session::{self, driver, hold, snapshot, trail};
use crate::state;

impl session::Session {
    /// Captures a 2-bit-per-variable [`snapshot::Snapshot`] of the current basis, optionally
    /// keeping dual steepest-edge weights according to `weights`.
    pub fn basis(&self, weights: snapshot::Weights) -> snapshot::Snapshot {
        let weights = match self.effective_last_engine() {
            super::ActiveEngine::Dual => weights,
            super::ActiveEngine::Primal | super::ActiveEngine::Sifting => snapshot::Weights::Drop,
        };
        snapshot::Snapshot::capture(
            self.model(),
            self.body.state.partition(),
            self.body.engines.dual().pricing(),
            weights,
        )
    }

    /// Installs `snapshot` as the engine's basis and rebuilds its LU factorization (charging the
    /// work, and the entries the restore writes, to the next solve).
    ///
    /// Fails with [`snapshot::Error::Foreign`] if the snapshot belongs to an unrelated model
    /// lineage, or [`snapshot::Error::Rows`] if it has more rows than this engine.
    pub fn load(&mut self, snapshot: &snapshot::Snapshot) -> Result<(), snapshot::Error> {
        let partition = snapshot.partition(self.spec.problem.model())?;

        self.load_partition(partition, snapshot.weights())
    }

    fn load_partition(
        &mut self,
        partition: state::partition::Partition,
        weights: Option<&snapshot::Carried>,
    ) -> Result<(), snapshot::Error> {
        self.history.continuation = driver::Continuation::Fresh;
        self.conclude(shared_basis::Optimum::Lost);
        let body = &mut *self.body;
        body.state.placement().restore(partition)?;
        body.engines.dual_mut().load(
            &mut body.basis,
            &mut body.state,
            &body.scaling,
            &mut self.stats.counters,
            weights,
        )?;
        body.invalidate_non_dual();
        self.history.warm_loaded = true;
        // The restore rewrote the partition, the nonbasic values and activity, and x; the load
        // reset the pricing's weights.
        let common = [
            self.body.state.partition().footprint(),
            self.body.state.nonbasic().footprint(),
            self.body.state.primal().footprint(),
        ]
        .into_iter()
        .fold(0, u64::saturating_add);
        let restored = match self.spec.settings.dispatch.method {
            policy::Method::Dual => {
                common.saturating_add(self.body.engines.dual().pricing().footprint())
            }
            policy::Method::Primal => common.saturating_add(self.body.engines.primal_footprint()),
            policy::Method::Sifting => common
                .saturating_add(self.body.engines.dual().pricing().footprint())
                .saturating_add(self.body.engines.primal_footprint()),
            policy::Method::Auto => {
                if self.spec.settings.dispatch.warm_method == policy::WarmMethod::PreferDualOnWarm {
                    common.saturating_add(self.body.engines.dual().pricing().footprint())
                } else {
                    common
                        .saturating_add(self.body.engines.dual().pricing().footprint())
                        .saturating_add(self.body.engines.primal_footprint())
                }
            }
        };
        self.body.basis.owe_copied(restored);
        self.tally();
        Ok(())
    }

    /// Restores the engine to a sound state after an error (such as [`solve::Error`](crate::solve::Error)),
    /// keeping only caller-set boxes, ranges, deactivated rows, and active objective, unwinding to
    /// `mark`, and loading `snapshot`.
    ///
    /// Preserves engine identity, trail marks at or before `mark`, row-set version, model,
    /// settings, counters, and diagnostics while invalidating any held hot start. Fails with
    /// [`RenewError`](session::RenewError) if `mark` or `snapshot` is invalid.
    pub fn renew(
        &mut self,
        mark: trail::Mark,
        snapshot: &snapshot::Snapshot,
    ) -> Result<(), session::RenewError> {
        self.history.trail.validate(mark)?;
        let partition = snapshot.partition(self.spec.problem.model())?;
        let state = state::State::renewed(
            self.spec.problem.model(),
            &self.body.scaling,
            &self.body.state,
        )?;
        self.tally();

        self.proofs.proof.forget(&mut self.stats.counters);
        self.preserve_trace_path(|session| {
            session
                .stats
                .diagnostics
                .absorb(&session.proofs.proof.tallied());
        });
        self.body.state = state;
        self.body.refresh(self.spec.settings);
        self.last_engine = super::ActiveEngine::default();
        *self.proofs.proof = proof::Proof::new();
        self.history.hot.forget();
        self.history.continuation = driver::Continuation::Fresh;
        self.history.optimum = shared_basis::Optimum::Lost;
        self.history.warm_loaded = false;
        self.body.fault = None;
        // The renewed iterate and the fresh basis were built entry by entry, owed with the
        // load's own restore to the next solve.
        let common = self
            .body
            .state
            .footprint()
            .saturating_add(self.body.basis.footprint());
        let built = match self.spec.settings.dispatch.method {
            policy::Method::Dual => common.saturating_add(self.body.engines.dual().footprint()),
            policy::Method::Primal => common.saturating_add(self.body.engines.primal_footprint()),
            policy::Method::Sifting => common
                .saturating_add(self.body.engines.dual().footprint())
                .saturating_add(self.body.engines.primal_footprint()),
            policy::Method::Auto => {
                if self.spec.settings.dispatch.warm_method == policy::WarmMethod::PreferDualOnWarm {
                    common.saturating_add(self.body.engines.dual().footprint())
                } else {
                    common
                        .saturating_add(self.body.engines.dual().footprint())
                        .saturating_add(self.body.engines.primal_footprint())
                }
            }
        };
        self.body.basis.owe_copied(built);
        self.undo(mark)?;
        self.load_partition(partition, snapshot.weights())?;
        Ok(())
    }

    /// Entries a [`Self::hold`] of the current state copies.
    pub fn hold_footprint(&self) -> u64 {
        let common = self
            .body
            .state
            .footprint()
            .saturating_add(self.body.basis.footprint());
        match self.spec.settings.dispatch.method {
            policy::Method::Dual => common.saturating_add(self.body.engines.dual().footprint()),
            policy::Method::Primal => common.saturating_add(self.body.engines.primal_footprint()),
            policy::Method::Sifting => common
                .saturating_add(self.body.engines.dual().footprint())
                .saturating_add(self.body.engines.primal_footprint()),
            policy::Method::Auto => {
                if self.spec.settings.dispatch.warm_method == policy::WarmMethod::PreferDualOnWarm {
                    common.saturating_add(self.body.engines.dual().footprint())
                } else {
                    common
                        .saturating_add(self.body.engines.dual().footprint())
                        .saturating_add(self.body.engines.primal_footprint())
                }
            }
        }
    }

    /// Entries a [`Self::resume`] to a hold of the current state copies.
    pub fn resume_footprint(&self) -> u64 {
        let common = self
            .body
            .state
            .resumed_footprint(&self.body.state)
            .saturating_add(self.body.basis.footprint());
        match self.spec.settings.dispatch.method {
            policy::Method::Dual => common.saturating_add(self.body.engines.dual().footprint()),
            policy::Method::Primal => common.saturating_add(self.body.engines.primal_footprint()),
            policy::Method::Sifting => common
                .saturating_add(self.body.engines.dual().footprint())
                .saturating_add(self.body.engines.primal_footprint()),
            policy::Method::Auto => {
                if self.spec.settings.dispatch.warm_method == policy::WarmMethod::PreferDualOnWarm {
                    common.saturating_add(self.body.engines.dual().footprint())
                } else {
                    common
                        .saturating_add(self.body.engines.dual().footprint())
                        .saturating_add(self.body.engines.primal_footprint())
                }
            }
        }
    }

    /// Saves the current basis, factorization, pricing weights, and state into the engine's single
    /// hot-start slot, invalidating any earlier [`hold::Hold`].
    ///
    /// The entries the save copies are charged to the next solve.
    pub fn hold(&mut self) -> hold::Hold {
        let copied = self.hold_footprint();
        let hold = self.history.hot.hold(
            self.history.trail.mark(),
            self.spec.settings,
            &self.body.state,
            &self.body.basis,
            &self.body.engines,
            (self.effective_last_engine(), self.history.optimum),
        );
        self.body.basis.owe_copied(copied);
        hold
    }

    /// Restores the state saved in `hold`, avoiding refactorization when returning to a held node.
    ///
    /// Fails with [`hold::Error::Foreign`] if `hold` came from another engine, or
    /// [`hold::Error::Stale`] if the hold was overwritten or cleared (by another hold,
    /// [`Session::renew`](session::Session::renew), or a row-set change) or if the engine's trail is
    /// not currently standing at the hold's mark.
    pub fn resume(&mut self, hold: &hold::Hold) -> Result<(), hold::Error> {
        let saved = self.history.hot.resume(*hold, &self.history.trail)?;
        if self.spec.settings != saved.settings() {
            return Err(hold::Error::Stale);
        }

        self.history.continuation = driver::Continuation::Fresh;
        let common = self
            .body
            .state
            .resumed_hold_footprint(saved.state())
            .saturating_add(saved.basis().footprint());
        let saved_primal = saved
            .primal()
            .map_or(0, crate::primal::HeldPrimal::footprint);
        let copied = match self.spec.settings.dispatch.method {
            policy::Method::Dual => common.saturating_add(saved.dual().footprint()),
            policy::Method::Primal => common.saturating_add(saved_primal),
            policy::Method::Sifting => common
                .saturating_add(saved.dual().footprint())
                .saturating_add(saved_primal),
            policy::Method::Auto => {
                if self.spec.settings.dispatch.warm_method == policy::WarmMethod::PreferDualOnWarm {
                    common.saturating_add(saved.dual().footprint())
                } else {
                    common
                        .saturating_add(saved.dual().footprint())
                        .saturating_add(saved_primal)
                }
            }
        };
        self.body.state.resume_hold(saved.state())?;
        self.body.basis.resume_hold(saved.basis());
        let body = &mut *self.body;
        body.engines.resume_from(
            &body.scaling,
            self.spec.settings,
            saved.dual(),
            saved.primal(),
        );
        self.history.warm_loaded = true;
        self.history.optimum = saved.optimum();
        self.last_engine = saved.last_engine();
        self.proofs.proof.forget(&mut self.stats.counters);
        self.proofs.proof.unbind();
        if saved.optimum() == shared_basis::Optimum::Factored {
            self.proofs.proof.settle(&mut self.stats.counters);
        }
        self.body.basis.owe_copied(copied);
        Ok(())
    }
}
