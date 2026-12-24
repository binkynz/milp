//! Stopped-bound certification, warm strict re-solves, and basis transfer
//! for [`session::LpSession`].

use std::sync::Arc;

use milp_core::clock;
use milp_core::util;
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{bound, policy as simplex_policy, session as simplex_session, solve};

use crate::lp_bridge::{basis, direct, fault, session};
use crate::policy;

pub(super) mod presolve;

impl session::LpSession {
    /// Re-solves from the current basis under unperturbed strict feasibility tolerances
    /// (`Polish::LADDER[0]`), then unconditionally restores the base simplex policy.
    pub fn solve_warm_strict(
        &mut self,
        request: session::LpRequest,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<session::LpOutcome, session::SessionError> {
        self.discard_pending_presolve_warm();
        let mut backup = self.simplex.begin_polish();
        let Some(&strict_rung) = simplex_policy::Polish::LADDER.first() else {
            return self.solve(request, cancel, clock);
        };
        let applied = fault::took(self.simplex.apply_polish_step(
            strict_rung,
            &mut backup,
            simplex_session::PolishBasisSource::Live,
        ));
        if applied != Ok(true) {
            let restored = self.finish_polish_with_cache_reset(backup, None, clock);
            let _ = applied?;
            restored?;
            return Ok(session::LpOutcome::Unsolved {
                cause: solve::Cause::Numerical(solve::Trouble::Residual),
                bound: None,
            });
        }
        let outcome = self.solve(request, cancel, clock);
        let opt_snap = if matches!(outcome, Ok(session::LpOutcome::Optimal { .. })) {
            Some(self.simplex.basis(simplex_snapshot::Weights::Keep))
        } else {
            None
        };
        let restored = self.finish_polish_with_cache_reset(backup, opt_snap.as_ref(), clock);
        let outcome = outcome?;
        restored?;
        Ok(outcome)
    }

    /// Invalidates cached basis handles and epoch around [`simplex_session::Session::finish_polish`]
    /// so external callers never retain stale `loaded_basis`/`held_basis` metadata across strict retries.
    pub(crate) fn finish_polish_with_cache_reset(
        &mut self,
        backup: simplex_session::PolishBackup,
        optimal_snap: Option<&simplex_snapshot::Snapshot>,
        clock: &mut clock::DetClock,
    ) -> Result<(), session::SessionError> {
        self.basis.basis_epoch.advance();
        self.basis.loaded_basis = None;
        self.basis.held_basis = None;
        self.simplex
            .finish_polish(backup, optimal_snap, clock)
            .map_err(|error| session::SessionError::Basis {
                error: error.into(),
            })
    }

    /// Rebuilds the simplex engine for the re-solve `pass`, keeping the active objective and, for
    /// a warm pass, loading `warm_snapshot` (or the session's current basis when `None`). Returns
    /// `false`, leaving the session unchanged, when that basis does not load. Only for a session
    /// without dynamic cuts or bound changes. The rebuild scans the model and the basis copy, both
    /// recorded on the next [`Self::solve`]'s clock.
    pub fn reseat(
        &mut self,
        pass: simplex_policy::Polish,
        warm_snapshot: Option<&simplex_snapshot::Snapshot>,
    ) -> Result<bool, session::SessionError> {
        let objective = self.simplex.active_objective();
        let mut simplex = simplex_session::Session::new(
            Arc::clone(&self.lowered.simplex_model),
            pass.apply(self.policy.to_simplex_policy()),
        );
        simplex.activate(objective).map_err(|error| {
            let slot = self
                .lowered
                .objective_ids
                .iter()
                .position(|&id| id == objective);
            fault::activation(error, session::SessionError::InvalidObjective { slot })
        })?;
        let mut copied = 0_u64;
        if pass.start() == simplex_policy::PolishStart::Warm {
            let owned_snapshot;
            let snapshot = match warm_snapshot {
                Some(snap) => snap,
                None => {
                    owned_snapshot = self.simplex.basis(simplex_snapshot::Weights::Keep);
                    &owned_snapshot
                }
            };
            let (statuses, weights) = snapshot.footprint();
            copied = u64::from(statuses).saturating_add(u64::from(weights));
            if !fault::took(simplex.load(snapshot))? {
                return Ok(false);
            }
        }
        let add = self.lowered.simplex_model.nonzeros().saturating_add(copied);
        self.diag.unrecorded_captures = self.diag.unrecorded_captures.saturating_add(add);
        self.simplex = simplex;
        self.basis.basis_epoch.advance();
        self.basis.loaded_basis = None;
        self.basis.held_basis = None;
        self.basis.presolve_warm_state = session::PresolveWarmState::Untried;
        self.diag.reduced_costs = None;
        self.diag.farkas_ray = None;
        self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.diag.presolve_baseline_scale = 1.0;
        self.diag.solve_baseline_scale = 1.0;

        Ok(true)
    }

    /// Certifies an exact safe dual lower bound from the current stopped iterate on `self.simplex`,
    /// falling back to bounded multiplier shifting when free-column steering sides refuse direct
    /// correction and the local auxiliary frame permits.
    ///
    /// Uses a strictly prefix-invariant local cap (`aux_cap`) independent of remaining global
    /// work; any outer global work limit must be enforced by a parent [`clock::DetClock`] stop
    /// frame (`push_stop_frame_sub_ticks`).
    ///
    /// Returns `Ok(None)` immediately when cancelled or when `self.simplex` has no stopped iterate
    /// (`iterate().is_none()`), avoiding post-limit LU factorization.
    pub fn certify_stopped_bound(
        &mut self,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<bound::Safe>, session::SessionError> {
        if clock::CancelToken::any_cancelled(cancel) || self.simplex.iterate().is_none() {
            return Ok(None);
        }

        let captured = std::mem::take(&mut self.diag.unrecorded_captures);
        if captured > 0 {
            clock.record(clock::CounterFamily::Scan, captured);
        }

        if clock.is_frame_expired() {
            return Ok(self
                .simplex
                .bound_direct_with_clock(clock)
                .map_err(direct::DirectError::from)?);
        }

        let aux_cap = policy::DetBudget::from_ticks(256).sub_ticks().max(1);
        let mut frame = clock.push_frame_sub_ticks(aux_cap);
        if let Some(sb) = self
            .simplex
            .bound_with_clock(frame.clock_mut())
            .map_err(direct::DirectError::from)?
        {
            let _ = frame.finish();
            return Ok(Some(sb));
        }

        if clock::CancelToken::any_cancelled(cancel) || frame.clock_mut().is_frame_expired() {
            let _ = frame.finish();
            return Ok(None);
        }

        let shifted = self
            .simplex
            .root_bound_with_clock(solve::Pivots::new(64), frame.clock_mut())
            .map_err(direct::DirectError::from)?;
        let _ = frame.finish();
        Ok(shifted)
    }

    /// Captures the current basis and crossover pricing snapshot.
    ///
    /// The capture's entries are recorded on the clock of the next [`Self::solve`].
    #[must_use]
    pub fn capture_basis(&mut self, capture_weights: basis::CaptureWeights) -> basis::BasisState {
        let cut_refs = self.active_dynamic_cut_refs();
        let cut_ref_count = util::sat_u64(cut_refs.len());
        let captured =
            basis::BasisState::capture(&self.simplex, capture_weights).with_cut_refs(cut_refs);
        let add = capture_entries(&captured).saturating_add(cut_ref_count);
        self.diag.unrecorded_captures = self.diag.unrecorded_captures.saturating_add(add);
        self.basis.loaded_basis = Some(session::LoadedBasisCache {
            state: captured.clone(),
            alignment: session::BasisAlignment::Aligned,
        });

        captured
    }

    /// Loads `state` onto the underlying simplex session.
    pub fn load_basis(&mut self, state: &basis::BasisState) -> Result<(), session::SessionError> {
        self.diag.farkas_ray = None;
        self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.discard_pending_presolve_warm();
        if self.basis.loaded_basis.as_ref().is_some_and(|cur| {
            cur.alignment == session::BasisAlignment::Aligned && cur.state.ptr_eq(state)
        }) {
            return Ok(());
        }
        self.basis.basis_epoch.advance();
        if let Err(err) = state.apply(&mut self.simplex) {
            self.basis.loaded_basis = None;
            return Err(err.into());
        }
        self.basis.loaded_basis = Some(session::LoadedBasisCache {
            state: state.clone(),
            alignment: session::BasisAlignment::Aligned,
        });

        Ok(())
    }

    /// Loads `state` onto the underlying simplex session, adapting basis statuses deterministically
    /// when dynamic cut counts or row lineage differ.
    pub fn load_basis_or_adapt(
        &mut self,
        state: &basis::BasisState,
    ) -> Result<(), session::SessionError> {
        self.diag.farkas_ray = None;
        self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.discard_pending_presolve_warm();
        if self.basis.loaded_basis.as_ref().is_some_and(|cur| {
            cur.alignment == session::BasisAlignment::Aligned && cur.state.ptr_eq(state)
        }) {
            return Ok(());
        }
        self.basis.basis_epoch.advance();
        let dst_cut_refs = self.active_dynamic_cut_refs();
        match basis::apply_or_adapt_tracked(state, &self.lowered, &mut self.simplex, &dst_cut_refs)
        {
            Ok(true) => {
                self.basis.loaded_basis = Some(session::LoadedBasisCache {
                    state: state.clone(),
                    alignment: session::BasisAlignment::Aligned,
                });
            }
            Ok(false) => self.basis.loaded_basis = None,
            Err(err) => {
                self.basis.loaded_basis = None;
                return Err(err.into());
            }
        }

        Ok(())
    }

    /// Converts a proven [`session::LpOutcome`] into a transferable [`basis::AuxSettlement`]
    /// if terminal (`Optimal`, `Infeasible`, or `Cutoff`), or `None` if `Unsolved`.
    #[must_use]
    pub fn build_aux_settlement(
        &self,
        outcome: &session::LpOutcome,
        work_sub_ticks: u64,
    ) -> Option<basis::AuxSettlement> {
        let basis_state = basis::BasisState::capture(&self.simplex, basis::CaptureWeights::Include)
            .with_cut_refs(self.active_dynamic_cut_refs());
        let settled = match outcome {
            session::LpOutcome::Optimal {
                objective_approx,
                safe_bound,
                primal,
                ..
            } => {
                let indexed = primal
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (u32::try_from(i).unwrap_or(u32::MAX), v))
                    .collect();
                basis::SettledOutcome::Optimal {
                    safe_bound: *safe_bound,
                    objective_approx: *objective_approx,
                    primal_values: indexed,
                }
            }
            session::LpOutcome::Infeasible {
                verified: true,
                margin,
            } => basis::SettledOutcome::Infeasible { margin: *margin },
            session::LpOutcome::Infeasible {
                verified: false, ..
            }
            | session::LpOutcome::Unsolved { .. } => {
                return None;
            }
            session::LpOutcome::Cutoff { safe_bound } => {
                basis::SettledOutcome::Cutoff { bound: *safe_bound }
            }
        };

        Some(basis::AuxSettlement::new(
            settled,
            basis_state,
            work_sub_ticks,
        ))
    }
}

/// Entries a basis capture touches: one per packed variable status and one per carried weight,
/// which the capture reads in variable order from its basic position.
pub(super) fn capture_entries(captured: &basis::BasisState) -> u64 {
    let (statuses, weights) = captured.snapshot.footprint();
    u64::from(statuses).saturating_add(u64::from(weights))
}

#[cfg(test)]
mod tests;
