//! Bounded presolve warm-starting, stopped-bound certification, and basis transfer
//! for [`session::LpSession`].

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use milp_core::clock;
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
    pub(crate) fn solve_warm_strict(
        &mut self,
        request: session::LpRequest,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<session::LpOutcome, session::SessionError> {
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
        self.basis_epoch.advance();
        self.loaded_basis = None;
        self.held_basis = None;
        let _ = self.simplex.finish_polish(backup, opt_snap.as_ref(), clock);
        outcome
    }

    /// Rebuilds the simplex engine for the re-solve `pass`, keeping the active objective and, for
    /// a warm pass, loading `warm_snapshot` (or the session's current basis when `None`). Returns
    /// `false`, leaving the session unchanged, when that basis does not load. Only for a session
    /// without dynamic cuts or bound changes. The rebuild scans the model and the basis copy, both
    /// recorded on the next [`Self::solve`]'s clock.
    pub(crate) fn reseat(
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
        self.unrecorded_captures = self
            .unrecorded_captures
            .saturating_add(self.lowered.simplex_model.nonzeros())
            .saturating_add(copied);
        self.simplex = simplex;
        self.basis_epoch.advance();
        self.loaded_basis = None;
        self.held_basis = None;
        self.presolve_warm_state = session::PresolveWarmState::Untried;
        self.last_reduced_costs = None;
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.last_presolve_baseline_scale = 1.0;
        self.last_solve_baseline_scale = 1.0;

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
    pub(crate) fn presolve_warm_start(
        &mut self,
        request: session::LpRequest,
        active_obj_slot: usize,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<session::PresolveWarmOutcome, session::SessionError> {
        if self.presolve_warm_state == session::PresolveWarmState::Attempted
            || self.loaded_basis.is_some()
            || !self.dynamic_cuts.is_empty()
            || self.restricted_base_rows
            || self.simplex.is_optimal()
            || self.simplex.counters().pivots > 0
        {
            return Ok(session::PresolveWarmOutcome::default());
        }
        self.presolve_warm_state = session::PresolveWarmState::Attempted;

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
            });
        }

        let red_model = presolved.model();
        let (red_snap, red_primals, red_pivots, red_baseline_scale) = if red_model.columns() == 0
            && red_model.rows() == 0
        {
            let Ok(snap) = simplex_snapshot::Snapshot::from_statuses(red_model, &[]) else {
                return Ok(session::PresolveWarmOutcome {
                    applied_warm: false,
                    red_pivots: 0,
                    presolve_sub_ticks: pre_spent,
                });
            };
            (snap, Some(Vec::new()), 0_u64, 1.0_f64)
        } else {
            // Reserve 25% of the remaining prefix-invariant warm-start budget so `primary_lp.solve`
            // can certify exact `Safe` bounds (or emit a partial safe bound if reduced LP hits budget).
            let avail_sub = warm_budget_sub.saturating_sub(pre_spent);
            if avail_sub == 0 {
                return Ok(session::PresolveWarmOutcome {
                    applied_warm: false,
                    red_pivots: 0,
                    presolve_sub_ticks: pre_spent,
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

            let red_outcome =
                match red_sess.solve_with_clock(red_req, cancel, warm_frame.clock_mut()) {
                    Ok(out) => out,
                    Err(_) => {
                        return Ok(session::PresolveWarmOutcome {
                            applied_warm: false,
                            red_pivots: red_sess.counters().pivots,
                            presolve_sub_ticks: pre_spent,
                        });
                    }
                };
            let (primals, usable) = match red_outcome {
                solve::Outcome::Optimal(view) => {
                    let vals: Vec<f64> = (0..red_model.columns())
                        .map(|c| {
                            red_model
                                .column_id(c)
                                .and_then(|cid| view.value(cid))
                                .unwrap_or(0.0)
                        })
                        .collect();
                    (Some(vals), true)
                }
                solve::Outcome::Unsolved(unsolved) if unsolved.cause == solve::Cause::Budget => {
                    let pivots_done = red_sess.counters().pivots;
                    let vals = red_sess.iterate().map(|it| {
                        (0..red_model.columns())
                            .map(|c| {
                                red_model
                                    .column_id(c)
                                    .and_then(|cid| it.value(cid))
                                    .unwrap_or(0.0)
                            })
                            .collect()
                    });
                    (vals, pivots_done > 0)
                }
                _ => (None, false),
            };
            let red_pivots = red_sess.counters().pivots;
            let red_baseline_scale = red_sess.last_solve_baseline_scale();
            if !usable {
                return Ok(session::PresolveWarmOutcome {
                    applied_warm: false,
                    red_pivots,
                    presolve_sub_ticks: pre_spent,
                });
            }
            let snap = red_sess.basis(simplex_snapshot::Weights::Drop);
            (snap, primals, red_pivots, red_baseline_scale)
        };

        let Ok(uncrushed) = presolved.stack().restore_basis(
            self.lowered.simplex_model.as_ref(),
            &red_snap,
            red_primals.as_deref(),
        ) else {
            return Ok(session::PresolveWarmOutcome {
                applied_warm: false,
                red_pivots,
                presolve_sub_ticks: pre_spent,
            });
        };
        if self.simplex.load(&uncrushed).is_err() {
            return Ok(session::PresolveWarmOutcome {
                applied_warm: false,
                red_pivots,
                presolve_sub_ticks: pre_spent,
            });
        }

        let (statuses_fp, weights_fp) = uncrushed.footprint();
        self.unrecorded_captures = self
            .unrecorded_captures
            .saturating_add(u64::from(statuses_fp).saturating_add(u64::from(weights_fp)));
        self.basis_epoch.advance();
        self.loaded_basis = None;
        self.last_reduced_costs = None;
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.last_presolve_baseline_scale = red_baseline_scale;

        Ok(session::PresolveWarmOutcome {
            applied_warm: true,
            red_pivots,
            presolve_sub_ticks: pre_spent,
        })
    }

    /// Certifies an exact safe dual lower bound from the current stopped iterate on `self.simplex`,
    /// falling back to bounded multiplier shifting when free-column steering sides refuse direct
    /// correction and remaining budget permits.
    ///
    /// Returns `Ok(None)` immediately when cancelled or when `self.simplex` has no stopped iterate
    /// (`iterate().is_none()`), avoiding post-limit LU factorization.
    pub(crate) fn certify_stopped_bound(
        &mut self,
        remaining_sub_ticks: Option<u64>,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<bound::Safe>, session::SessionError> {
        if clock::CancelToken::flag_cancelled(cancel) || self.simplex.iterate().is_none() {
            return Ok(None);
        }

        let captured = std::mem::take(&mut self.unrecorded_captures);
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
        self.unrecorded_captures = self
            .unrecorded_captures
            .saturating_add(capture_entries(&captured))
            .saturating_add(cut_ref_count);
        self.loaded_basis = Some(session::LoadedBasisCache {
            state: captured.clone(),
            alignment: session::BasisAlignment::Aligned,
        });

        captured
    }

    /// Loads `state` onto the underlying simplex session.
    pub fn load_basis(&mut self, state: &basis::BasisState) -> Result<(), session::SessionError> {
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        if self.loaded_basis.as_ref().is_some_and(|cur| {
            cur.alignment == session::BasisAlignment::Aligned && cur.state.ptr_eq(state)
        }) {
            return Ok(());
        }
        self.basis_epoch.advance();
        if let Err(err) = state.apply(&mut self.simplex) {
            self.loaded_basis = None;
            return Err(err.into());
        }
        self.loaded_basis = Some(session::LoadedBasisCache {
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
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        if self.loaded_basis.as_ref().is_some_and(|cur| {
            cur.alignment == session::BasisAlignment::Aligned && cur.state.ptr_eq(state)
        }) {
            return Ok(());
        }
        self.basis_epoch.advance();
        let dst_cut_refs = self.active_dynamic_cut_refs();
        match basis::apply_or_adapt_tracked(state, &self.lowered, &mut self.simplex, &dst_cut_refs)
        {
            Ok(true) => {
                self.loaded_basis = Some(session::LoadedBasisCache {
                    state: state.clone(),
                    alignment: session::BasisAlignment::Aligned,
                });
            }
            Ok(false) => self.loaded_basis = None,
            Err(err) => {
                self.loaded_basis = None;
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
