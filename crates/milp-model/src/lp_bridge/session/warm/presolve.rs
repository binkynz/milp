//! Bounded LP presolve warm-starting, resume, and basis uncrushing for [`session::LpSession`].

use milp_core::clock;
use milp_exact::value;
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{
    bound, model as simplex_model, presolve as simplex_presolve, session as simplex_session, solve,
};

use crate::lp_bridge::session::state::InvalidateReason;
use crate::lp_bridge::{direct, fault, session};
use crate::policy;

/// How a steering solve of the reduced LP ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stop {
    Optimal,
    Infeasible,
    Budget,
    Cancelled,
    /// Cutoff or numerical trouble.
    Undecided,
}

impl session::LpSession {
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
    ///
    /// Fails with [`session::SessionError::Direct`] when presolve or the reduced solve breaks an
    /// internal invariant; numerical trouble only leaves the start cold.
    pub fn presolve_warm_start(
        &mut self,
        request: session::LpRequest,
        active_obj_slot: usize,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<session::PresolveWarmOutcome, session::SessionError> {
        if !self.starts_cold() {
            return Ok(session::PresolveWarmOutcome::default());
        }
        self.basis.presolve_warm_state = session::PresolveWarmState::Attempted;

        let warm_budget_sub = request.work.sub_ticks().max(1);
        let mut warm_frame = clock.push_frame_sub_ticks(warm_budget_sub);
        let orig_model = self.lowered.simplex_model.as_ref();
        let t_pre = warm_frame.clock_mut().spent_sub_ticks();
        let outcome = simplex_presolve::presolve_with_clock(
            orig_model,
            simplex_presolve::PresolveConfig::default(),
            cancel,
            warm_frame.clock_mut(),
        );
        let pre_spent = warm_frame
            .clock_mut()
            .spent_sub_ticks()
            .saturating_sub(t_pre);
        let report = |status, applied_warm, red_pivots| session::PresolveWarmOutcome {
            applied_warm,
            red_pivots,
            presolve_sub_ticks: pre_spent,
            status,
        };
        let not_settled = report(session::PresolveWarmStatus::NotSettled, false, 0);
        let Some(presolved) = settled_presolve(outcome)? else {
            return Ok(not_settled);
        };
        if warm_frame.clock_mut().is_frame_expired()
            || !presolved.stats().reduced()
            || !has_meaningful_presolve_reduction(orig_model, presolved.model(), presolved.stats())
        {
            return Ok(not_settled);
        }

        let red_model = presolved.model();
        if red_model.columns() == 0 && red_model.rows() == 0 {
            let Ok(snap) = simplex_snapshot::Snapshot::from_statuses(red_model, &[]) else {
                return Ok(not_settled);
            };
            let basis = presolved
                .stack()
                .restore_basis(orig_model, &snap, Some(&[]));
            let applied_warm = self.load_uncrushed_basis(basis, 1.0)?;
            return Ok(report(
                session::PresolveWarmStatus::Settled,
                applied_warm,
                0,
            ));
        }

        // Reserve 25% of the remaining prefix-invariant warm-start budget so `primary_lp.solve`
        // can certify exact `Safe` bounds (or emit a partial safe bound if reduced LP hits budget).
        let avail_sub = warm_budget_sub.saturating_sub(pre_spent);
        if avail_sub == 0 {
            return Ok(not_settled);
        }
        let rem_sub = (avail_sub.saturating_mul(3) / 4).max(1);
        let rem_cap = clock::QuantizedCap::from_sub_ticks(rem_sub);
        let mut reduced = milp_lp::presolve::ReducedLp::new(
            *presolved,
            self.policy.to_simplex_policy(),
            self.nested_execution(),
        );
        self.activate_reduced(&mut reduced, active_obj_slot)?;
        let stop = solve_steering(
            &mut reduced.session,
            request.pivots,
            rem_cap,
            cancel,
            warm_frame.clock_mut(),
        )?;
        let red_pivots = reduced.session.counters().pivots;
        let (status, applied_warm) = match stop {
            Stop::Optimal => (
                session::PresolveWarmStatus::Settled,
                self.apply_reduced_basis(&reduced)?,
            ),
            Stop::Budget => {
                if !clock::CancelToken::any_cancelled(cancel) {
                    self.basis.presolve_warm_state = session::PresolveWarmState::Pending(Box::new(
                        session::PendingPresolveWarm {
                            reduced,
                            active_obj_slot,
                        },
                    ));
                }
                (session::PresolveWarmStatus::BudgetPaused, red_pivots > 0)
            }
            Stop::Infeasible | Stop::Cancelled | Stop::Undecided => {
                (session::PresolveWarmStatus::NotSettled, false)
            }
        };

        Ok(report(status, applied_warm, red_pivots))
    }

    /// Whether nothing has solved, loaded, or extended this session yet.
    fn starts_cold(&self) -> bool {
        matches!(
            self.basis.presolve_warm_state,
            session::PresolveWarmState::Untried
        ) && self.basis.loaded_basis.is_none()
            && self.cuts.cuts.is_empty()
            && !self.row_origins.is_restricted()
            && !self.simplex.is_optimal()
            && self.simplex.counters().pivots == 0
    }

    fn activate_reduced(
        &self,
        reduced: &mut milp_lp::presolve::ReducedLp,
        slot: usize,
    ) -> Result<(), session::SessionError> {
        if slot == 0 {
            return Ok(());
        }
        let invalid = || session::SessionError::InvalidObjective { slot: Some(slot) };
        let &oid = self.lowered.objective_ids.get(slot).ok_or_else(invalid)?;
        reduced
            .session
            .activate(oid)
            .map_err(|error| fault::activation(error, invalid()))
    }

    /// Resumes an in-progress reduced presolve LP session paused at `Cause::Budget`, continuing
    /// directly on the smaller presolved model with live LU and dual weights before uncrushing once
    /// onto `self.simplex`.
    ///
    /// When the reduced solve stops again on `Cause::Budget`, the uncrushed basis is applied to
    /// `self.simplex` and `Pending` stays live so the caller can certify a lifted exact bound via
    /// [`Self::certify_pending_presolve_bound`] before dropping `Pending`.
    ///
    /// Cancellation or an expired clock frame, before or during the reduced solve, keeps `Pending`
    /// so a later call resumes from the same basis.
    ///
    /// Fails with [`session::SessionError::Direct`] when the reduced solve breaks an internal
    /// invariant, dropping `Pending`.
    pub fn resume_presolve_warm(
        &mut self,
        pivots: policy::PositiveCount,
        work: policy::DetBudget,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<session::PresolveWarmOutcome, session::SessionError> {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(session::PresolveWarmOutcome::default());
        }
        let session::PresolveWarmState::Pending(mut pending) = std::mem::replace(
            &mut self.basis.presolve_warm_state,
            session::PresolveWarmState::Attempted,
        ) else {
            return Ok(session::PresolveWarmOutcome::default());
        };
        // The full model has moved on for good, so the paused one is dropped.
        if !self.cuts.cuts.is_empty()
            || self.row_origins.is_restricted()
            || self.simplex.is_optimal()
        {
            return Ok(session::PresolveWarmOutcome::default());
        }

        let execution = self.nested_execution();
        let reduced = &mut pending.reduced;
        reduced.session.set_execution(execution);
        let pivots_before = reduced.session.counters().pivots;
        let stop = solve_steering(&mut reduced.session, pivots, work.as_cap(), cancel, clock)?;
        let total_pivots = reduced.session.counters().pivots;
        let status = match stop {
            Stop::Optimal | Stop::Infeasible => session::PresolveWarmStatus::Settled,
            Stop::Budget => session::PresolveWarmStatus::BudgetPaused,
            Stop::Cancelled | Stop::Undecided => session::PresolveWarmStatus::NotSettled,
        };
        let has_basis = match stop {
            Stop::Optimal => true,
            Stop::Infeasible | Stop::Budget => total_pivots > 0,
            Stop::Cancelled | Stop::Undecided => false,
        };
        let applied_warm = has_basis && self.apply_reduced_basis(&pending.reduced)?;
        if matches!(stop, Stop::Budget | Stop::Cancelled) {
            self.basis.presolve_warm_state = session::PresolveWarmState::Pending(pending);
        }
        Ok(session::PresolveWarmOutcome {
            applied_warm,
            red_pivots: total_pivots.saturating_sub(pivots_before),
            presolve_sub_ticks: 0,
            status,
        })
    }

    /// Returns the lifted exact bound already held on a paused reduced presolve session without
    /// running a new exact evaluation or consuming clock budget.
    #[must_use]
    pub fn held_pending_presolve_bound(&self) -> Option<value::Value> {
        let session::PresolveWarmState::Pending(ref pending) = self.basis.presolve_warm_state
        else {
            return None;
        };
        let sb = pending.reduced.session.held_bound()?;
        lift_presolved_bound(&pending.reduced.stack, pending.active_obj_slot, sb)
    }

    /// Certifies an exact lifted emergency dual lower bound directly from the paused reduced
    /// presolved LP iterate when Pass-1 full-model polish is skipped before steering heuristics.
    ///
    /// Matches [`Self::certify_stopped_bound`]: when the clock frame has expired, a single direct
    /// evaluation (`bound_direct_with_clock`) still runs without correction or pivoting and keeps
    /// the tighter of the newly certified bound and any already-held bound.
    pub fn certify_pending_presolve_bound(
        &mut self,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<value::Value>, session::SessionError> {
        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(self.held_pending_presolve_bound());
        }
        let session::PresolveWarmState::Pending(ref mut pending) = self.basis.presolve_warm_state
        else {
            return Ok(None);
        };
        if pending.reduced.session.iterate().is_none() {
            return Ok(self.held_pending_presolve_bound());
        }
        let Some(sb) = pending
            .reduced
            .session
            .bound_direct_with_clock(clock)
            .map_err(direct::DirectError::from)?
        else {
            return Ok(None);
        };
        Ok(lift_presolved_bound(
            &pending.reduced.stack,
            pending.active_obj_slot,
            sb,
        ))
    }

    /// Uncrushes and loads a budget-paused reduced presolve LP basis (with adapted pricing weights)
    /// onto `self.simplex` when the reduced session has pivoted and `self.simplex` is still cold
    /// and unmodified, returning `true` if the basis was applied and failing on an engine fault.
    pub fn settle_pending_presolve_warm(&mut self) -> Result<bool, session::SessionError> {
        let session::PresolveWarmState::Pending(pending) = std::mem::replace(
            &mut self.basis.presolve_warm_state,
            session::PresolveWarmState::Attempted,
        ) else {
            return Ok(false);
        };
        if pending.reduced.session.counters().pivots > 0
            && self.basis.loaded_basis.is_none()
            && self.cuts.cuts.is_empty()
            && !self.row_origins.is_restricted()
            && !self.simplex.is_optimal()
            && self.simplex.counters().pivots == 0
        {
            return self.apply_reduced_basis(&pending.reduced);
        }

        Ok(false)
    }

    /// Uncrushes the basis `reduced` stands on onto `self.simplex`, returning `true` if it loaded.
    fn apply_reduced_basis(
        &mut self,
        reduced: &milp_lp::presolve::ReducedLp,
    ) -> Result<bool, session::SessionError> {
        self.load_uncrushed_basis(
            reduced.restore_basis(self.lowered.simplex_model.as_ref()),
            reduced.session.last_solve_baseline_scale(),
        )
    }

    fn load_uncrushed_basis(
        &mut self,
        basis: Result<simplex_snapshot::Snapshot, simplex_presolve::PostsolveError>,
        red_baseline_scale: f64,
    ) -> Result<bool, session::SessionError> {
        let Ok(uncrushed) = basis else {
            return Ok(false);
        };
        if !fault::took(self.simplex.load(&uncrushed))? {
            return Ok(false);
        }

        let (statuses_fp, weights_fp) = uncrushed.footprint();
        let add = u64::from(statuses_fp).saturating_add(u64::from(weights_fp));
        self.diag.unrecorded_captures = self.diag.unrecorded_captures.saturating_add(add);
        self.invalidate_solve_state(InvalidateReason::BasisReplaced);
        self.diag.presolve_baseline_scale = red_baseline_scale;

        Ok(true)
    }
}

/// Returns the reduced model, or `None` when presolve stopped early or proved infeasibility and
/// the full model is left to decide; an internal fault propagates.
pub(super) fn settled_presolve(
    outcome: simplex_presolve::Outcome,
) -> Result<Option<Box<simplex_presolve::Presolved>>, session::SessionError> {
    match outcome {
        simplex_presolve::Outcome::Presolved(presolved) => Ok(Some(presolved)),
        simplex_presolve::Outcome::Fault(fault) => Err(direct::DirectError::from(fault).into()),
        _ => Ok(None),
    }
}

/// Solves a reduced session for steering only.
///
/// A solve reports numerical trouble as [`solve::Outcome::Unsolved`], so an `Err` always means a
/// broken engine invariant and propagates instead of passing for an unsettled warm start.
pub(super) fn solve_steering(
    red_sess: &mut simplex_session::Session,
    pivots: policy::PositiveCount,
    work: clock::QuantizedCap,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Stop, session::SessionError> {
    let request =
        solve::Request::new(solve::Budget::new(solve::Pivots::new(pivots.get())).with_work(work))
            .with_bound(solve::Bound::SteeringOnly);
    let outcome = red_sess
        .solve_with_clock(request, cancel, clock)
        .map_err(direct::DirectError::from)?;
    Ok(match outcome {
        solve::Outcome::Optimal(_) => Stop::Optimal,
        solve::Outcome::Infeasible(_) => Stop::Infeasible,
        solve::Outcome::Unsolved(solve::Unsolved {
            cause: solve::Cause::Budget,
            ..
        }) => Stop::Budget,
        solve::Outcome::Unsolved(solve::Unsolved {
            cause: solve::Cause::Cancelled,
            ..
        }) => Stop::Cancelled,
        _ => Stop::Undecided,
    })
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
