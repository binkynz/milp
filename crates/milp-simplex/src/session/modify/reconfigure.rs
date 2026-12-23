//! Session policy reconfiguration, primal refinement, and polish ladder transitions.

use std::sync::LazyLock;

use milp_core::clock;

use crate::basis as shared_basis;
use crate::bound::proof;
use crate::session::{self, driver, snapshot};
use crate::{policy, scale, state};

impl session::Session {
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
        self.body.engines.dual_mut().set_raise(raise);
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
        self.body.basis.set_tolerances(self.spec.settings);
        if let Some(primal) = &mut self.body.engines.primal {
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
    ///
    /// A failure keeps the scaling and settings the session had; an invariant error also stands
    /// until [`Self::renew`], as one of [`Self::set_method`] does.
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
            && LazyLock::get(&self.body).is_none_or(|body| {
                body.basis.inverse().status() == shared_basis::inverse::Status::Unfactored
            });
        let saved_snap = (!cold).then(|| self.basis(snapshot::Weights::Drop));
        let scaling = scale::Scaling::of(self.spec.problem.model(), next.scaling);
        let crash_mode = if cold {
            next.dispatch.crash
        } else {
            policy::Crash::Off
        };
        let settings = self.spec.settings;
        let replaced = self.exchange_scaling((mode, scaling));
        let rebuilt = self
            .rebuild_polish_session(next, crash_mode, true)
            .map_err(snapshot::Error::from)
            .and_then(|()| saved_snap.map_or(Ok(()), |snap| self.load(&snap)));
        if let Err(err) = rebuilt {
            // The iterate may already be the new scaling's.
            let _ = self.exchange_scaling(replaced);
            self.spec.settings = settings;
            if let snapshot::Error::Invariant(fault) = err {
                self.body.fault = Some(fault);
            }
        }
        rebuilt
    }

    /// Applies [`Self::set_method`], [`Self::set_scaling`] and [`Self::set_perturbation_seed`] in
    /// that order, or changes none of the three settings if one of them fails.
    pub fn apply_config(
        &mut self,
        method: policy::Method,
        scaling: policy::Scaling,
        seed: u64,
    ) -> Result<(), snapshot::Error> {
        let configured = self.spec.settings.dispatch.method;
        self.set_method(method)?;
        if let Err(err) = self.set_scaling(scaling) {
            self.spec.settings.dispatch.method = configured;
            return Err(err);
        }
        self.set_perturbation_seed(seed);
        Ok(())
    }

    /// Refines basic primal values `x_B` in place on the current factored basis via compensated
    /// residual FTRAN steps, recording touched linear-algebra operations onto `clock`.
    pub fn refine_primals_with_clock(
        &mut self,
        clock: &mut clock::DetClock,
    ) -> Result<bool, session::InvariantError> {
        if self.body.basis.inverse().status() != shared_basis::inverse::Status::Factored {
            return Ok(false);
        }
        let body = &mut *self.body;
        body.basis.refine_primals(&body.scaling, &mut body.state)?;
        self.body.engines.dual_mut().invalidate_pricing();
        self.flush_basis_touched_to_clock(clock);
        Ok(true)
    }

    fn flush_basis_touched_to_clock(&mut self, clock: &mut clock::DetClock) {
        let touched = self.body.basis.take_touched();
        let ops = touched.solves().saturating_add(touched.passes.recomputed);
        if ops > 0 {
            clock.record(clock::CounterFamily::Engine, ops);
        }
        self.stats.counters.touched.absorb(touched);
    }

    /// Captures the pre-polish policy and basis snapshot (with carried weights) before running
    /// [`policy::Polish::LADDER`].
    pub fn begin_polish(&self) -> super::PolishBackup {
        super::PolishBackup {
            base_policy: self.spec.settings,
            saved_scaling: None,
            init_snap: self.basis(snapshot::Weights::Keep),
            origin: if self.lanes.landed() && self.is_optimal() {
                super::Origin::Barrier
            } else {
                super::Origin::Simplex
            },
        }
    }

    /// Applies one [`policy::Polish`] rung onto this session in place, restoring `backup`'s
    /// pre-polish basis when `source == PolishBasisSource::RestoreInitial` and charging all
    /// setup/rebuild work via `owe_copied` onto the next solve.
    pub fn apply_polish_step(
        &mut self,
        polish: policy::Polish,
        backup: &mut super::PolishBackup,
        source: super::PolishBasisSource,
    ) -> Result<(), snapshot::Error> {
        if source == super::PolishBasisSource::RestoreInitial {
            if backup.origin == super::Origin::Barrier {
                self.restart(backup)?;
                backup.origin = super::Origin::Restarted;
                return Ok(());
            }
            self.keep_restarted(backup);
        }
        let next = polish.apply(backup.base_policy);
        let scaling_changed = next.scaling.mode != self.spec.problem.mode;
        let cold = polish.start() == policy::PolishStart::Cold;

        if !cold && !scaling_changed {
            if source == super::PolishBasisSource::RestoreInitial {
                if self.body.state.costs().altered() {
                    self.body.state.restore_costs();
                }
                self.load(&backup.init_snap)?;
            } else if self.body.state.costs().altered()
                && next.perturbation.mode == policy::Perturbation::Off
            {
                self.body.state.restore_costs();
                self.body.reprice()?;
                self.body.basis.distrust_for_load();
            } else {
                self.body.basis.distrust_for_load();
            }
            self.spec.settings = next;
            self.body.apply_policy(next);
            self.history.continuation = driver::Continuation::Fresh;
            self.conclude(shared_basis::Optimum::Lost);
            return Ok(());
        }

        let new_scaling_built = if scaling_changed {
            if backup
                .saved_scaling
                .as_ref()
                .is_some_and(|&(mode, _)| mode == next.scaling.mode)
            {
                if let Some(orig) = backup.saved_scaling.take() {
                    let _ = self.exchange_scaling(orig);
                }
                false
            } else {
                let scaling = scale::Scaling::of(self.spec.problem.model(), next.scaling);
                let prev = self.exchange_scaling((next.scaling.mode, scaling));
                backup.saved_scaling.get_or_insert(prev);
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
        mut backup: super::PolishBackup,
        optimal_snap: Option<&snapshot::Snapshot>,
        clock: &mut clock::DetClock,
    ) -> Result<(), snapshot::Error> {
        self.keep_restarted(&mut backup);
        let base = backup.base_policy;
        if let Some(orig) = backup.saved_scaling.take() {
            let _ = self.exchange_scaling(orig);
            self.rebuild_polish_session(base, policy::Crash::Off, false)?;
            match optimal_snap {
                Some(snap) => self.load(&snap.without_weights())?,
                None => self.load(&backup.init_snap)?,
            }
            self.settle_copies(clock);
            return Ok(());
        }

        let target_matches_live = optimal_snap.is_some_and(|snap| {
            self.body.basis.inverse().status() == shared_basis::inverse::Status::Factored
                && self.basis(snapshot::Weights::Drop).statuses_match(snap)
        });
        if optimal_snap.is_some() && target_matches_live {
            if self.body.state.costs().altered() {
                self.body.state.restore_costs();
                self.body.reprice()?;
                self.flush_basis_touched_to_clock(clock);
            }
            self.spec.settings = base;
            self.body.apply_policy(base);
            self.body.basis.distrust_for_load();
            self.history.continuation = driver::Continuation::Fresh;
            self.conclude(shared_basis::Optimum::Lost);
            self.settle_copies(clock);
            return Ok(());
        }

        if self.body.state.costs().altered() {
            self.body.state.restore_costs();
        }
        self.spec.settings = base;
        self.body.apply_policy(base);
        self.load(optimal_snap.unwrap_or(&backup.init_snap))?;
        self.settle_copies(clock);
        Ok(())
    }

    // Back to a cold start under the pre-polish policy, for a simplex that solves without a race.
    fn restart(&mut self, backup: &mut super::PolishBackup) -> Result<(), session::InvariantError> {
        if let Some(orig) = backup.saved_scaling.take() {
            let _ = self.exchange_scaling(orig);
        }
        let alone = policy::SimplexPolicy {
            race: policy::RacePolicy::Off,
            ..backup.base_policy
        };
        self.rebuild_polish_session(alone, alone.dispatch.crash, true)?;
        self.history.restarted_at = self.stats.counters.solves;
        Ok(())
    }

    // Once the simplex solved from its restart, its optimum takes the place of the barrier's.
    fn keep_restarted(&self, backup: &mut super::PolishBackup) {
        if backup.origin == super::Origin::Restarted && self.is_optimal() {
            backup.init_snap = self.basis(snapshot::Weights::Keep);
            backup.origin = super::Origin::Simplex;
        }
    }

    // Swaps the scaled matrix and its mode for `next`; the caller rebuilds what reads them.
    fn exchange_scaling(
        &mut self,
        (mode, scaling): (policy::Scaling, scale::Scaling),
    ) -> (policy::Scaling, scale::Scaling) {
        (
            std::mem::replace(&mut self.spec.problem.mode, mode),
            std::mem::replace(&mut self.body.scaling, scaling),
        )
    }

    fn rebuild_polish_session(
        &mut self,
        next: policy::SimplexPolicy,
        crash: policy::Crash,
        include_matrix_scan: bool,
    ) -> Result<(), session::InvariantError> {
        self.tally();
        let prev_copied = self.body.basis.pending_copied();
        self.spec.settings = next;
        let (model, scaling) = (self.spec.problem.model(), &self.body.scaling);
        let (mut renewed, crashed) =
            state::State::renewed_with_crash(model, scaling, &self.body.state, crash)?;
        if matches!(
            next.dispatch.method,
            policy::Method::Primal | policy::Method::Sifting
        ) && !crashed
        {
            renewed.reposition_for_primal_cold(model)?;
        }
        self.proofs.proof.forget(&mut self.stats.counters);
        self.preserve_trace_path(|session| {
            session
                .stats
                .diagnostics
                .absorb(&session.proofs.proof.tallied());
        });
        self.body.state = renewed;
        self.body.refresh(next);
        if crashed {
            self.body.engines.dual_mut().mark_unweighed();
            self.body.basis.mark_crashed();
        }
        self.last_engine = session::ActiveEngine::default();
        *self.proofs.proof = proof::Proof::new();
        self.history.hot.forget();
        self.history.continuation = driver::Continuation::Fresh;
        self.history.warm_loaded = false;
        self.conclude(shared_basis::Optimum::Lost);
        let setup_cost = self.polish_setup_footprint(include_matrix_scan || crashed);
        self.body
            .basis
            .owe_copied(prev_copied.saturating_add(setup_cost));
        Ok(())
    }

    fn polish_setup_footprint(&self, include_matrix_scan: bool) -> u64 {
        let common = self
            .body
            .state
            .footprint()
            .saturating_add(self.body.basis.footprint());
        let engine_fp = match self.spec.settings.dispatch.method {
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
        if include_matrix_scan {
            let scaling = &self.body.scaling;
            let vars = u64::from(scaling.structurals()).saturating_add(u64::from(scaling.rows()));
            let nnz = u64::try_from(scaling.by_column().nonzeros()).unwrap_or(u64::MAX);
            engine_fp.saturating_add(vars).saturating_add(nnz)
        } else {
            engine_fp
        }
    }
}
