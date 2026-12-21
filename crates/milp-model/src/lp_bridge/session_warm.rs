//! Bounded presolve warm-starting, stopped-bound certification, and basis transfer
//! for [`session::LpSession`].

use std::sync::{Arc, atomic::AtomicBool};

use milp_core::clock;
use milp_exact::value;
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{
    bound, model as simplex_model, policy as simplex_policy, presolve as simplex_presolve,
    session as simplex_session, solve,
};

use crate::lp_bridge::{basis, direct, session};
use crate::policy;

impl session::LpSession {
    /// Re-solves from the current basis under unperturbed strict feasibility tolerances
    /// (`Polish::LADDER[0]`), then unconditionally restores the base simplex policy.
    pub fn solve_warm_strict(
        &mut self,
        request: session::LpRequest,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<session::LpOutcome, session::SessionError> {
        self.discard_pending_presolve_warm();
        let mut backup = self.simplex.begin_polish();
        let Some(&strict_rung) = simplex_policy::Polish::LADDER.first() else {
            return self.solve(request, cancel, clock);
        };
        if self
            .simplex
            .apply_polish_step(
                strict_rung,
                &mut backup,
                simplex_session::PolishBasisSource::Live,
            )
            .is_err()
        {
            let _ = self.simplex.finish_polish(backup, None, clock);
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
        self.basis.basis_epoch.advance();
        self.basis.loaded_basis = None;
        self.basis.held_basis = None;
        let _ = self.simplex.finish_polish(backup, opt_snap.as_ref(), clock);
        outcome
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
        simplex.activate(objective).map_err(|_| {
            let slot = self
                .lowered
                .objective_ids
                .iter()
                .position(|&id| id == objective);
            session::SessionError::InvalidObjective {
                slot: slot.unwrap_or(usize::MAX),
            }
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
            if simplex.load(snapshot).is_err() {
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

    /// Runs bounded exact `i128` LP presolve on a cold Node-0 session, solves the reduced model
    /// with steering bounds, and uncrushes its basis onto `self.simplex` so the subsequent
    /// [`Self::solve`] certifies exact bounds, reduced costs, and live tableau in minimal polish
    /// pivots.
    ///
    /// Runs a bounded LP presolve (`presolve_with_clock`) + reduced LP solve (`SteeringOnly`) when
    /// `self` starts cold with no loaded basis or dynamic cuts, uncrushing the resulting basis onto
    /// `self.simplex` so `self.solve` can certify exact `Safe` bounds and the live LU tableau in
    /// near-zero polish pivots.
    ///
    /// `request.work` must be a strictly prefix-invariant local cap independent of remaining global
    /// work; any outer global work limit must be enforced by a parent [`clock::DetClock`] stop
    /// frame (`push_stop_frame_sub_ticks`).
    pub fn presolve_warm_start(
        &mut self,
        request: session::LpRequest,
        active_obj_slot: usize,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<session::PresolveWarmOutcome, session::SessionError> {
        if !matches!(
            self.basis.presolve_warm_state,
            session::PresolveWarmState::Untried
        ) || self.basis.loaded_basis.is_some()
            || !self.cuts.cuts.is_empty()
            || self.row_origins.is_restricted()
            || self.simplex.is_optimal()
            || self.simplex.counters().pivots > 0
        {
            return Ok(session::PresolveWarmOutcome::default());
        }
        self.basis.presolve_warm_state = session::PresolveWarmState::Attempted;

        let warm_budget_sub = request.work.sub_ticks().max(1);
        let mut warm_frame = clock.push_frame_sub_ticks(warm_budget_sub);
        let orig_model = self.lowered.simplex_model.as_ref();
        let t_pre = warm_frame.clock_mut().spent_sub_ticks();
        let presolved = match simplex_presolve::presolve_with_clock(
            orig_model,
            simplex_presolve::PresolveConfig::default(),
            cancel,
            warm_frame.clock_mut(),
        ) {
            simplex_presolve::Outcome::Presolved(p) => p,
            _ => {
                let pre_spent = warm_frame
                    .clock_mut()
                    .spent_sub_ticks()
                    .saturating_sub(t_pre);
                return Ok(session::PresolveWarmOutcome {
                    applied_warm: false,
                    red_pivots: 0,
                    presolve_sub_ticks: pre_spent,
                    status: session::PresolveWarmStatus::NotSettled,
                });
            }
        };
        let pre_spent = warm_frame
            .clock_mut()
            .spent_sub_ticks()
            .saturating_sub(t_pre);
        if warm_frame.clock_mut().is_frame_expired()
            || !presolved.stats().reduced()
            || !has_meaningful_presolve_reduction(orig_model, presolved.model(), presolved.stats())
        {
            return Ok(session::PresolveWarmOutcome {
                applied_warm: false,
                red_pivots: 0,
                presolve_sub_ticks: pre_spent,
                status: session::PresolveWarmStatus::NotSettled,
            });
        }

        let red_model = presolved.model();
        if red_model.columns() == 0 && red_model.rows() == 0 {
            let Ok(snap) = simplex_snapshot::Snapshot::from_statuses(red_model, &[]) else {
                return Ok(session::PresolveWarmOutcome {
                    applied_warm: false,
                    red_pivots: 0,
                    presolve_sub_ticks: pre_spent,
                    status: session::PresolveWarmStatus::NotSettled,
                });
            };
            let empty_primals = Vec::new();
            let applied_warm =
                self.apply_uncrushed_basis(&presolved, &snap, Some(&empty_primals), 1.0);
            return Ok(session::PresolveWarmOutcome {
                applied_warm,
                red_pivots: 0,
                presolve_sub_ticks: pre_spent,
                status: session::PresolveWarmStatus::Settled,
            });
        }

        // Reserve 25% of the remaining prefix-invariant warm-start budget so `primary_lp.solve`
        // can certify exact `Safe` bounds (or emit a partial safe bound if reduced LP hits budget).
        let avail_sub = warm_budget_sub.saturating_sub(pre_spent);
        if avail_sub == 0 {
            return Ok(session::PresolveWarmOutcome {
                applied_warm: false,
                red_pivots: 0,
                presolve_sub_ticks: pre_spent,
                status: session::PresolveWarmStatus::NotSettled,
            });
        }
        let rem_sub = (avail_sub.saturating_mul(3) / 4).max(1);
        let rem_cap = clock::QuantizedCap::from_sub_ticks(rem_sub);
        let mut red_sess = simplex_session::Session::new(
            Arc::new(red_model.clone()),
            self.policy.to_simplex_policy(),
        );
        if active_obj_slot > 0 {
            let oid = self
                .lowered
                .objective_ids
                .get(active_obj_slot)
                .copied()
                .ok_or(session::SessionError::InvalidObjective {
                    slot: active_obj_slot,
                })?;
            red_sess
                .activate(oid)
                .map_err(|_| session::SessionError::InvalidObjective {
                    slot: active_obj_slot,
                })?;
        }
        let red_req = solve::Request::new(
            solve::Budget::new(solve::Pivots::new(request.pivots.get())).with_work(rem_cap),
        )
        .with_bound(solve::Bound::SteeringOnly);

        let red_outcome = match red_sess.solve_with_clock(red_req, cancel, warm_frame.clock_mut()) {
            Ok(out) => out,
            Err(_) => {
                return Ok(session::PresolveWarmOutcome {
                    applied_warm: false,
                    red_pivots: red_sess.counters().pivots,
                    presolve_sub_ticks: pre_spent,
                    status: session::PresolveWarmStatus::NotSettled,
                });
            }
        };

        let (primals, is_optimal, hit_budget) = match red_outcome {
            solve::Outcome::Optimal(view) => {
                let vals = extract_reduced_primals(red_model, |cid| view.value(cid));
                (Some(vals), true, false)
            }
            solve::Outcome::Unsolved(unsolved) if unsolved.cause == solve::Cause::Budget => {
                (None, false, true)
            }
            _ => (None, false, false),
        };
        let red_pivots = red_sess.counters().pivots;
        if is_optimal {
            let snap = red_sess.basis(simplex_snapshot::Weights::Keep);
            let red_baseline_scale = red_sess.last_solve_baseline_scale();
            let applied_warm = self.apply_uncrushed_basis(
                &presolved,
                &snap,
                primals.as_deref(),
                red_baseline_scale,
            );
            return Ok(session::PresolveWarmOutcome {
                applied_warm,
                red_pivots,
                presolve_sub_ticks: pre_spent,
                status: session::PresolveWarmStatus::Settled,
            });
        }
        if hit_budget {
            if !clock::CancelToken::flag_cancelled(cancel) {
                self.basis.presolve_warm_state =
                    session::PresolveWarmState::Pending(Box::new(session::PendingPresolveWarm {
                        presolved,
                        red_sess,
                        active_obj_slot,
                    }));
            }
            return Ok(session::PresolveWarmOutcome {
                applied_warm: red_pivots > 0,
                red_pivots,
                presolve_sub_ticks: pre_spent,
                status: session::PresolveWarmStatus::BudgetPaused,
            });
        }
        Ok(session::PresolveWarmOutcome {
            applied_warm: false,
            red_pivots,
            presolve_sub_ticks: pre_spent,
            status: session::PresolveWarmStatus::NotSettled,
        })
    }

    /// Resumes an in-progress reduced presolve LP session paused at `Cause::Budget`, continuing
    /// directly on the smaller presolved model with live LU and dual weights before uncrushing once
    /// onto `self.simplex`.
    ///
    /// When the reduced solve stops again on `Cause::Budget`, the uncrushed basis is applied to
    /// `self.simplex` and `Pending` stays live so the caller can certify a lifted exact bound via
    /// [`Self::certify_pending_presolve_bound`] before dropping `Pending`.
    pub fn resume_presolve_warm(
        &mut self,
        pivots: policy::PositiveCount,
        work: policy::DetBudget,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<session::PresolveWarmOutcome, session::SessionError> {
        let session::PresolveWarmState::Pending(mut pending) = std::mem::replace(
            &mut self.basis.presolve_warm_state,
            session::PresolveWarmState::Attempted,
        ) else {
            return Ok(session::PresolveWarmOutcome::default());
        };
        if !self.cuts.cuts.is_empty()
            || self.row_origins.is_restricted()
            || self.simplex.is_optimal()
            || clock::CancelToken::flag_cancelled(cancel)
            || clock.is_frame_expired()
        {
            return Ok(session::PresolveWarmOutcome::default());
        }

        let pivots_before = pending.red_sess.counters().pivots;
        let red_req = solve::Request::new(
            solve::Budget::new(solve::Pivots::new(pivots.get())).with_work(work.as_cap()),
        )
        .with_bound(solve::Bound::SteeringOnly);
        let red_outcome = pending.red_sess.solve_with_clock(red_req, cancel, clock);
        let red_model = pending.presolved.model();
        let (primals, status) = match red_outcome {
            Ok(solve::Outcome::Optimal(view)) => {
                let vals = extract_reduced_primals(red_model, |cid| view.value(cid));
                (Some(vals), session::PresolveWarmStatus::Settled)
            }
            Ok(solve::Outcome::Infeasible(_)) => (None, session::PresolveWarmStatus::Settled),
            Ok(solve::Outcome::Unsolved(unsolved)) if unsolved.cause == solve::Cause::Budget => {
                (None, session::PresolveWarmStatus::BudgetPaused)
            }
            _ => (None, session::PresolveWarmStatus::NotSettled),
        };
        let red_pivots = pending
            .red_sess
            .counters()
            .pivots
            .saturating_sub(pivots_before);
        if status == session::PresolveWarmStatus::NotSettled {
            return Ok(session::PresolveWarmOutcome {
                applied_warm: false,
                red_pivots,
                presolve_sub_ticks: 0,
                status,
            });
        }
        let applied_warm = if primals.is_none() && pending.red_sess.counters().pivots == 0 {
            false
        } else {
            let final_primals = primals.or_else(|| {
                pending
                    .red_sess
                    .iterate()
                    .map(|it| extract_reduced_primals(red_model, |cid| it.value(cid)))
            });
            let snap = pending.red_sess.basis(simplex_snapshot::Weights::Keep);
            let red_baseline_scale = pending.red_sess.last_solve_baseline_scale();
            self.apply_uncrushed_basis(
                &pending.presolved,
                &snap,
                final_primals.as_deref(),
                red_baseline_scale,
            )
        };
        if status == session::PresolveWarmStatus::BudgetPaused {
            self.basis.presolve_warm_state = session::PresolveWarmState::Pending(pending);
        }
        Ok(session::PresolveWarmOutcome {
            applied_warm,
            red_pivots,
            presolve_sub_ticks: 0,
            status,
        })
    }

    /// Certifies an exact lifted emergency dual lower bound directly from the paused reduced
    /// presolved LP iterate when Pass-1 full-model polish is skipped before steering heuristics.
    pub fn certify_pending_presolve_bound(
        &mut self,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<value::Value>, session::SessionError> {
        if clock::CancelToken::flag_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(None);
        }
        let session::PresolveWarmState::Pending(ref mut pending) = self.basis.presolve_warm_state
        else {
            return Ok(None);
        };
        if pending.red_sess.iterate().is_none() {
            return Ok(None);
        }
        let Some(sb) = pending
            .red_sess
            .bound_direct_with_clock(clock)
            .map_err(direct::DirectError::from)?
        else {
            return Ok(None);
        };
        Ok(lift_presolved_bound(
            pending.presolved.stack(),
            pending.active_obj_slot,
            sb,
        ))
    }

    /// Uncrushes and loads a budget-paused reduced presolve LP basis (with adapted pricing weights)
    /// onto `self.simplex` when the reduced session has pivoted and `self.simplex` is still cold
    /// and unmodified, returning `true` if the basis was applied.
    pub fn apply_pending_presolve_warm(&mut self) -> bool {
        let session::PresolveWarmState::Pending(pending) = std::mem::replace(
            &mut self.basis.presolve_warm_state,
            session::PresolveWarmState::Attempted,
        ) else {
            return false;
        };
        if pending.red_sess.counters().pivots > 0
            && self.basis.loaded_basis.is_none()
            && self.cuts.cuts.is_empty()
            && !self.row_origins.is_restricted()
            && !self.simplex.is_optimal()
            && self.simplex.counters().pivots == 0
        {
            return self.apply_pending_partial_basis(&pending);
        }

        false
    }

    pub(super) fn apply_pending_partial_basis(
        &mut self,
        pending: &session::PendingPresolveWarm,
    ) -> bool {
        let red_model = pending.presolved.model();
        let red_primals = pending
            .red_sess
            .iterate()
            .map(|it| extract_reduced_primals(red_model, |cid| it.value(cid)));
        let snap = pending.red_sess.basis(simplex_snapshot::Weights::Keep);
        let red_baseline_scale = pending.red_sess.last_solve_baseline_scale();
        self.apply_uncrushed_basis(
            &pending.presolved,
            &snap,
            red_primals.as_deref(),
            red_baseline_scale,
        )
    }

    fn apply_uncrushed_basis(
        &mut self,
        presolved: &simplex_presolve::Presolved,
        red_snap: &simplex_snapshot::Snapshot,
        red_primals: Option<&[f64]>,
        red_baseline_scale: f64,
    ) -> bool {
        let Ok(uncrushed) = presolved.stack().restore_basis(
            self.lowered.simplex_model.as_ref(),
            red_snap,
            red_primals,
        ) else {
            return false;
        };
        if self.simplex.load(&uncrushed).is_err() {
            return false;
        }

        let (statuses_fp, weights_fp) = uncrushed.footprint();
        let add = u64::from(statuses_fp).saturating_add(u64::from(weights_fp));
        self.diag.unrecorded_captures = self.diag.unrecorded_captures.saturating_add(add);
        self.basis.basis_epoch.advance();
        self.basis.loaded_basis = None;
        self.diag.reduced_costs = None;
        self.diag.farkas_ray = None;
        self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.diag.presolve_baseline_scale = red_baseline_scale;

        true
    }

    /// Certifies an exact safe dual lower bound from the current stopped iterate on `self.simplex`,
    /// falling back to bounded multiplier shifting when free-column steering sides refuse direct
    /// correction and remaining budget permits.
    ///
    /// Returns `Ok(None)` immediately when cancelled or when `self.simplex` has no stopped iterate
    /// (`iterate().is_none()`), avoiding post-limit LU factorization.
    pub fn certify_stopped_bound(
        &mut self,
        remaining_sub_ticks: Option<u64>,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<bound::Safe>, session::SessionError> {
        if clock::CancelToken::flag_cancelled(cancel) || self.simplex.iterate().is_none() {
            return Ok(None);
        }

        let captured = std::mem::take(&mut self.diag.unrecorded_captures);
        if captured > 0 {
            clock.record(clock::CounterFamily::Scan, captured);
        }

        if remaining_sub_ticks == Some(0) || clock.is_frame_expired() {
            return Ok(self
                .simplex
                .bound_direct_with_clock(clock)
                .map_err(direct::DirectError::from)?);
        }

        let aux_cap = policy::DetBudget::from_ticks(256).sub_ticks().max(1);
        let mut frame = clock.push_bounded_frame_sub_ticks(aux_cap, remaining_sub_ticks);
        if let Some(sb) = self
            .simplex
            .bound_with_clock(frame.clock_mut())
            .map_err(direct::DirectError::from)?
        {
            let _ = frame.finish();
            return Ok(Some(sb));
        }

        if clock::CancelToken::flag_cancelled(cancel) || frame.clock_mut().is_frame_expired() {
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
        let cut_ref_count = u64::try_from(cut_refs.len()).unwrap_or(u64::MAX);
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

/// Extracts a dense primal iterate vector in reduced-model column order from a simplex view/iterate.
fn extract_reduced_primals(
    red_model: &simplex_model::Model,
    lookup: impl Fn(simplex_model::column::Id) -> Option<f64>,
) -> Vec<f64> {
    (0..red_model.columns())
        .map(|c| red_model.column_id(c).and_then(&lookup).unwrap_or(0.0))
        .collect()
}

/// Reconstructs original-model steering primals in `col_map` order directly from a paused
/// reduced LP session iterate without mutating or loading `self.simplex`.
pub(super) fn uncrush_pending_iterate_primals(
    pending: &session::PendingPresolveWarm,
    col_map: &[simplex_model::column::Id],
) -> Option<Vec<f64>> {
    let red_iter = pending.red_sess.iterate()?;
    let stack = pending.presolved.stack();
    let orig_cols = usize::try_from(stack.orig_columns()).ok()?;
    let mut primals = vec![0.0_f64; orig_cols];
    let mut statuses = vec![simplex_snapshot::Status::Lower; orig_cols];

    for (orig_slot, mapped) in stack.col_map().iter().enumerate() {
        if let Some(red_col) = mapped {
            *primals.get_mut(orig_slot)? = red_iter.value(*red_col).unwrap_or(0.0);
            *statuses.get_mut(orig_slot)? = red_iter
                .status(*red_col)
                .unwrap_or(simplex_snapshot::Status::Lower);
        }
    }

    for step in stack.steps().iter().rev() {
        match step {
            simplex_presolve::Reduction::FixedVar { col, value }
            | simplex_presolve::Reduction::ParallelFixed { col, value, .. } => {
                let slot = usize::try_from(col.get()).ok()?;
                *primals.get_mut(slot)? = *value as f64;
            }
            simplex_presolve::Reduction::SubstitutedCol {
                col,
                coeff,
                rhs,
                terms,
                ..
            } => {
                uncrush_substituted_primal(
                    *col,
                    coeff.as_i64() as f64,
                    *rhs,
                    terms,
                    &mut primals,
                    &mut statuses,
                )?;
            }
            simplex_presolve::Reduction::SubstitutedScaledCol {
                col,
                coeff,
                rhs,
                terms,
                ..
            } => {
                uncrush_substituted_primal(
                    *col,
                    *coeff as f64,
                    *rhs,
                    terms,
                    &mut primals,
                    &mut statuses,
                )?;
            }
            simplex_presolve::Reduction::ParallelMerged {
                col,
                partner,
                partner_bounds,
                col_bounds,
            } => {
                uncrush_parallel_primal(
                    *col,
                    *partner,
                    *partner_bounds,
                    *col_bounds,
                    1.0,
                    &mut primals,
                    &mut statuses,
                )?;
            }
            simplex_presolve::Reduction::ParallelScaledMerged {
                col,
                partner,
                partner_bounds,
                col_bounds,
                scale,
            } => {
                uncrush_parallel_primal(
                    *col,
                    *partner,
                    *partner_bounds,
                    *col_bounds,
                    scale.get() as f64,
                    &mut primals,
                    &mut statuses,
                )?;
            }
            simplex_presolve::Reduction::ParallelRowMerged { .. } | _ => {}
        }
    }

    let mut out = Vec::with_capacity(col_map.len());
    for &cid in col_map {
        let slot = usize::try_from(cid.get()).ok()?;
        out.push(*primals.get(slot)?);
    }
    Some(out)
}

fn uncrush_substituted_primal(
    col: simplex_model::column::Id,
    divisor: f64,
    rhs: i64,
    terms: &[(simplex_model::column::Id, simplex_model::term::Coefficient)],
    primals: &mut [f64],
    statuses: &mut [simplex_snapshot::Status],
) -> Option<()> {
    if divisor == 0.0 {
        return None;
    }
    let col_slot = usize::try_from(col.get()).ok()?;
    let mut acc = rhs as f64;
    for &(other, coeff) in terms {
        let other_slot = usize::try_from(other.get()).ok()?;
        acc -= (*primals.get(other_slot)?) * (coeff.get() as f64);
    }
    *primals.get_mut(col_slot)? = acc / divisor;
    *statuses.get_mut(col_slot)? = simplex_snapshot::Status::Basic;
    Some(())
}

fn uncrush_parallel_primal(
    col: simplex_model::column::Id,
    partner: simplex_model::column::Id,
    partner_bounds: simplex_model::column::Bounds,
    col_bounds: simplex_model::column::Bounds,
    scale_f: f64,
    primals: &mut [f64],
    statuses: &mut [simplex_snapshot::Status],
) -> Option<()> {
    let partner_slot = usize::try_from(partner.get()).ok()?;
    let col_slot = usize::try_from(col.get()).ok()?;
    let partner_status = *statuses.get(partner_slot)?;
    match partner_status {
        simplex_snapshot::Status::Lower | simplex_snapshot::Status::Upper => {
            *statuses.get_mut(col_slot)? = partner_status;
            let (x_part, x_col) = if partner_status == simplex_snapshot::Status::Lower {
                (partner_bounds.lower() as f64, col_bounds.lower() as f64)
            } else {
                (partner_bounds.upper() as f64, col_bounds.upper() as f64)
            };
            *primals.get_mut(partner_slot)? = x_part;
            *primals.get_mut(col_slot)? = x_col;
        }
        simplex_snapshot::Status::Basic => {
            let sum_val = *primals.get(partner_slot)?;
            let col_lo = col_bounds.lower() as f64;
            let part_lo = partner_bounds.lower() as f64;
            let part_hi = partner_bounds.upper() as f64;
            let cand_partner = sum_val - scale_f * col_lo;
            if cand_partner <= part_hi + 1e-9 {
                *statuses.get_mut(col_slot)? = simplex_snapshot::Status::Lower;
                *primals.get_mut(col_slot)? = col_lo;
                *primals.get_mut(partner_slot)? = cand_partner.max(part_lo);
            } else {
                *statuses.get_mut(partner_slot)? = simplex_snapshot::Status::Upper;
                *statuses.get_mut(col_slot)? = simplex_snapshot::Status::Basic;
                *primals.get_mut(partner_slot)? = part_hi;
                *primals.get_mut(col_slot)? = (sum_val - part_hi) / scale_f;
            }
        }
    }
    Some(())
}

/// Lifts an exact reduced-LP safe dual lower bound back to original-model minimization units.
fn lift_presolved_bound(
    stack: &simplex_presolve::PostsolveStack,
    active_obj_slot: usize,
    red_safe: bound::Safe,
) -> Option<value::Value> {
    let gcd = *stack.objective_gcds().get(active_obj_slot)?;
    let offset = *stack.objective_offsets().get(active_obj_slot)?;
    if gcd <= 0 {
        return None;
    }
    red_safe
        .value()
        .checked_mul_i128(gcd)?
        .checked_add(value::Value::from_i128(offset))
}

/// Returns `true` when LP presolve shrunk rows, columns, or nonzeros by at least 5%,
/// tightened bounds at least once per column on average, or solved the model completely,
/// avoiding duplicate session allocation and `SteeringOnly` solving on negligible reductions.
fn has_meaningful_presolve_reduction(
    orig: &simplex_model::Model,
    red: &simplex_model::Model,
    stats: simplex_presolve::Stats,
) -> bool {
    if red.rows() == 0 && red.columns() == 0 {
        return true;
    }
    let row_diff = u64::from(orig.rows().saturating_sub(red.rows()));
    let col_diff = u64::from(orig.columns().saturating_sub(red.columns()));
    let nnz_diff = orig.nonzeros().saturating_sub(red.nonzeros());
    let row_ok = orig.rows() > 0 && row_diff.saturating_mul(20) >= u64::from(orig.rows());
    let col_ok = orig.columns() > 0 && col_diff.saturating_mul(20) >= u64::from(orig.columns());
    let nnz_ok = orig.nonzeros() > 0 && nnz_diff.saturating_mul(20) >= orig.nonzeros();
    let tighten_ok = orig.columns() > 0
        && u64::from(stats.rows.activity_tightenings) >= u64::from(orig.columns());
    row_ok || col_ok || nnz_ok || tighten_ok
}

/// Entries a basis capture touches: one per packed variable status and one per carried weight,
/// which the capture reads in variable order from its basic position.
pub(super) fn capture_entries(captured: &basis::BasisState) -> u64 {
    let (statuses, weights) = captured.snapshot.footprint();
    u64::from(statuses).saturating_add(u64::from(weights))
}

#[cfg(test)]
mod tests;
