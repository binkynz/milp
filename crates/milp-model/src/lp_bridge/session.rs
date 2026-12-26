//! Incremental LP relaxation session bridging search node domain changes,
//! scaled cutting-plane appends, basis snapshots, and verification boundaries.

mod cuts;
pub(crate) mod exact;
mod state;
mod types;
mod warm;

use std::sync::Arc;

use milp_core::{clock, domain, exec, problem, row_origin, util};
use milp_exact::number;
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{bound, counter, model as simplex_model, session as simplex_session, solve};

pub use self::cuts::{LpTableau, LpTableauBasic, LpTableauPosition, LpTableauRowOrigin};
pub use self::exact::{
    BoundProof, CutoffProof, DyadicMultiplier, FarkasRay, FarkasRayEntry, FarkasRowOrigin,
};
pub use self::types::{
    ActiveDynamicCutRow, LpOutcome, LpRequest, PresolveWarmOutcome, PresolveWarmStatus,
    SessionError,
};
use crate::kernel::model;
use crate::lp_bridge::{basis, direct, fault, verify};
use crate::policy;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DynamicCutScope {
    Global,
    NodeLocal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BaseRowOrigin {
    Linear(usize),
    Card(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct DynamicCutRow {
    pub(super) row: simplex_model::row::Id,
    pub(super) active: bool,
    pub(super) scope: DynamicCutScope,
    pub(super) row_ref: Option<row_origin::RowRef>,
    pub(super) terms: Vec<(problem::column::Id, i64)>,
    pub(super) range: domain::Range,
}

/// Opaque single-slot hot-start receipt captured by [`LpSession::hold`].
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LpHold(simplex_session::hold::Hold);

/// Reduced LP session paused at `Cause::Budget` during the initial warm-start burst,
/// ready to resume in place with its live LU factorization and dual weights intact.
pub(super) struct PendingPresolveWarm {
    pub(super) reduced: milp_lp::presolve::ReducedLp,
    pub(super) active_obj_slot: usize,
}

/// Tracks whether bounded LP presolve warm-start is untried, paused mid-solve, or finished.
#[derive(Default)]
pub(super) enum PresolveWarmState {
    #[default]
    Untried,
    Pending(Box<PendingPresolveWarm>),
    Attempted,
}

/// Monotonic epoch incremented whenever an external basis load or reset replaces the live basis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BasisEpoch(u64);

impl BasisEpoch {
    /// Returns the raw monotonic epoch counter.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    pub(super) fn advance(&mut self) {
        self.0 = self.0.saturating_add(1);
    }
}

/// Monotonic epoch incremented whenever dynamic cut rows or base model structure change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StructureEpoch(u64);

impl StructureEpoch {
    /// Returns the raw monotonic epoch counter.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    pub(super) fn advance(&mut self) {
        self.0 = self.0.saturating_add(1);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BasisAlignment {
    Aligned,
    Diverged,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct LoadedBasisCache {
    pub(super) state: basis::BasisState,
    pub(super) alignment: BasisAlignment,
}

/// Stateful incremental dual simplex relaxation session for branch-and-bound nodes.
#[non_exhaustive]
pub struct LpSession {
    pub(super) lowered: Arc<direct::LoweredModel>,
    pub(super) simplex: simplex_session::Session,
    pub(super) policy: policy::LpBridgePolicy,
    execution: exec::Execution,
    cuts: state::DynamicCutTable,
    basis: state::BasisCacheState,
    row_origins: state::BaseRowOriginMode,
    diag: state::LastSolveDiagnostics,
}

impl LpSession {
    /// Builds an incremental [`LpSession`] from an already lowered LP model.
    #[must_use]
    pub fn from_lowered(
        lowered: Arc<direct::LoweredModel>,
        lp_policy: policy::LpBridgePolicy,
    ) -> Self {
        let simplex_policy = lp_policy.to_simplex_policy();
        let simplex =
            simplex_session::Session::new(Arc::clone(&lowered.simplex_model), simplex_policy);

        Self {
            lowered,
            simplex,
            policy: lp_policy,
            execution: exec::Execution::Inline,
            cuts: state::DynamicCutTable::default(),
            basis: state::BasisCacheState::default(),
            row_origins: state::BaseRowOriginMode::default(),
            diag: state::LastSolveDiagnostics::default(),
        }
    }

    /// Lowers a canonical [`model::Model`] and constructs a stateful [`LpSession`].
    pub fn from_kernel_model(
        km: &model::Model,
        lp_policy: policy::LpBridgePolicy,
    ) -> Result<Self, SessionError> {
        let lowered = Arc::new(direct::lower_kernel_model(km)?);

        Ok(Self::from_lowered(lowered, lp_policy))
    }

    /// Lowers a validated [`problem::Problem`] and constructs a stateful [`LpSession`].
    pub fn from_problem(
        prob: &problem::Problem,
        lp_policy: policy::LpBridgePolicy,
    ) -> Result<Self, SessionError> {
        let lowered = Arc::new(direct::lower_problem(prob)?);

        Ok(Self::from_lowered(lowered, lp_policy))
    }

    /// Active LP bridge policy.
    #[must_use]
    pub const fn policy(&self) -> policy::LpBridgePolicy {
        self.policy
    }

    /// Sets how the two engines racing on a cold solve run: side by side given two or more
    /// workers, otherwise in turn. Outcomes, work and pivots are the same either way.
    ///
    /// Every solve asks for a nested executor again, so a session handed to a worker of a running
    /// epoch solves inline there.
    pub fn set_execution(&mut self, execution: exec::Execution) {
        self.execution = execution;
    }

    // The executor a solve starting on this thread may use: one worker for each racing engine.
    fn nested_execution(&self) -> exec::Execution {
        let engines = exec::WorkerCount::new(2).unwrap_or(exec::WorkerCount::ONE);

        self.execution.sub_executor(engines)
    }

    /// The account of the last cold solve that considered an engine race, if any did. A race on
    /// the reduced model of a presolve warm start is not reported.
    #[must_use]
    pub fn race_report(&self) -> Option<simplex_session::race::Report> {
        self.simplex.race_report()
    }

    /// Lowered model mapping shared with this session.
    #[must_use]
    pub fn lowered(&self) -> &Arc<direct::LoweredModel> {
        &self.lowered
    }

    /// Current column primal iterate values from the latest factored or stopped LP solve, or
    /// `None` when there is none or any value is not finite.
    #[must_use]
    pub fn primal_iterate(&self) -> Option<Vec<f64>> {
        if let Some(iter) = self.simplex.iterate() {
            let primals: Vec<f64> = self
                .lowered
                .col_map
                .iter()
                .map(|&col| iter.value(col))
                .collect::<Option<Vec<_>>>()?;
            return primals.iter().all(|v| v.is_finite()).then_some(primals);
        }

        if let PresolveWarmState::Pending(ref pending) = self.basis.presolve_warm_state {
            let primals = pending.reduced.uncrush_iterate()?;
            return map_finite_primals(&self.lowered.col_map, &primals);
        }

        None
    }

    /// Steering-only column primal hint: prefers the paused barrier's last nearly feasible
    /// interior point (mapping `self.simplex` directly or uncrushing a pending presolved session
    /// into canonical column order), falling back to [`Self::primal_iterate`] when no valid
    /// finite interior point is available.
    ///
    /// Because `best_interior_primal()` is only `Some` while a race is paused (never at
    /// `Factored`), this never displaces an optimal iterate, certifies no bound, and leaves
    /// [`simplex_session::Session::is_optimal`] untouched.
    #[must_use]
    pub fn steering_primal_iterate(&self) -> Option<Vec<f64>> {
        self.interior_iterate().or_else(|| self.primal_iterate())
    }

    fn interior_iterate(&self) -> Option<Vec<f64>> {
        if let Some(interior) = self.simplex.best_interior_primal() {
            return map_finite_primals(&self.lowered.col_map, interior);
        }

        if let PresolveWarmState::Pending(ref pending) = self.basis.presolve_warm_state {
            let primals = pending.reduced.uncrush_interior_primal()?;
            return map_finite_primals(&self.lowered.col_map, &primals);
        }

        None
    }

    /// Returns `true` when an in-progress reduced presolve LP session is waiting to resume.
    #[must_use]
    pub fn has_pending_presolve_warm(&self) -> bool {
        matches!(
            self.basis.presolve_warm_state,
            PresolveWarmState::Pending(_)
        )
    }

    /// Discards any paused presolved LP session, marking warm-start as attempted.
    pub fn discard_pending_presolve_warm(&mut self) {
        if matches!(
            self.basis.presolve_warm_state,
            PresolveWarmState::Pending(_)
        ) {
            self.basis.presolve_warm_state = PresolveWarmState::Attempted;
        }
    }

    /// Cumulative internal simplex performance counters.
    pub fn counters(&self) -> counter::Counters {
        self.simplex.counters()
    }

    /// Returns the level slot corresponding to the currently active minimization objective,
    /// or `None` if the active objective identifier is not mapped in [`Self::lowered`].
    #[must_use]
    pub fn active_objective_slot(&self) -> Option<usize> {
        let oid = self.simplex.active_objective();
        self.lowered.objective_ids.iter().position(|&id| id == oid)
    }

    /// Switches active minimization objective to level slot `obj_slot`.
    pub fn activate_objective(&mut self, obj_slot: usize) -> Result<(), SessionError> {
        self.diag.farkas_ray = None;
        self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.discard_pending_presolve_warm();
        let oid = self.lowered.objective_ids.get(obj_slot).copied().ok_or(
            SessionError::InvalidObjective {
                slot: Some(obj_slot),
            },
        )?;
        self.simplex.activate(oid).map_err(|error| {
            fault::activation(
                error,
                SessionError::InvalidObjective {
                    slot: Some(obj_slot),
                },
            )
        })
    }

    /// Captures a full simplex basis snapshot (including pricing weights) for warm re-solve ladders.
    pub fn snapshot(&self) -> simplex_snapshot::Snapshot {
        self.simplex.basis(simplex_snapshot::Weights::Keep)
    }

    /// Exact safe reduced costs captured from the latest optimal [`Self::solve`] when requested.
    #[must_use]
    pub fn last_reduced_costs(&self) -> Option<&verify::RawReducedCostBundle> {
        self.diag.reduced_costs.as_ref()
    }

    /// Takes and clears the cached reduced-cost bundle from the latest solve.
    pub fn take_reduced_costs(&mut self) -> Option<verify::RawReducedCostBundle> {
        self.diag.reduced_costs.take()
    }

    /// Puts back reduced costs taken by [`Self::take_reduced_costs`], so a temporary re-solve
    /// that is rewound afterwards leaves the caller's cached reduced costs untouched.
    pub(crate) fn restore_reduced_costs(&mut self, saved: Option<verify::RawReducedCostBundle>) {
        self.diag.reduced_costs = saved;
    }

    /// Borrows the exact Farkas ray recorded by the latest infeasible solve, if any.
    pub fn last_farkas_ray(&self) -> Option<&FarkasRay> {
        self.diag.farkas_ray.as_ref()
    }

    /// Vertex confirmation classification from the latest [`Self::solve`].
    #[must_use]
    pub const fn last_vertex_confirmation(&self) -> solve::solution::VertexConfirmation {
        self.diag.vertex_confirmation
    }

    /// Dual simplex pivots executed during the latest [`Self::solve`].
    #[must_use]
    pub const fn last_solve_pivots(&self) -> u64 {
        self.diag.solve_pivots
    }

    /// Projects `actual_sub_ticks` from the latest solve onto an un-starved full-matrix baseline.
    #[must_use]
    pub fn last_solve_anchor_sub_ticks(&self, actual_sub_ticks: u64) -> u64 {
        if self.diag.solve_baseline_scale > 1.0 && actual_sub_ticks > 0 {
            let scaled = (actual_sub_ticks as f64) * self.diag.solve_baseline_scale;
            if scaled.is_finite() {
                (scaled.round() as u64).max(actual_sub_ticks)
            } else {
                actual_sub_ticks
            }
        } else {
            actual_sub_ticks
        }
    }

    /// Executes incremental dual simplex metered onto `clock`, honoring `request.bound_mode`.
    pub fn solve(
        &mut self,
        request: LpRequest,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<LpOutcome, SessionError> {
        self.solve_with_rc_cutoff(request, None, cancel, clock)
    }

    /// Active monotonic basis epoch counter.
    #[must_use]
    pub const fn basis_epoch(&self) -> BasisEpoch {
        self.basis.basis_epoch
    }

    /// Active monotonic structure epoch counter.
    #[must_use]
    pub const fn structure_epoch(&self) -> StructureEpoch {
        self.basis.structure_epoch
    }

    /// Returns `true` when `loaded_basis` currently holds an aligned snapshot matching the live
    /// simplex basis partition.
    #[must_use]
    pub fn has_loaded_basis(&self) -> bool {
        self.basis
            .loaded_basis
            .as_ref()
            .is_some_and(|cur| cur.alignment == BasisAlignment::Aligned)
    }

    /// Executes incremental dual simplex metered onto `clock`, optionally filtering extracted
    /// reduced costs against `rc_raw_cutoff` (`strict_rc_cutoff - offset`).
    pub fn solve_with_rc_cutoff(
        &mut self,
        request: LpRequest,
        rc_raw_cutoff: Option<&number::Rational>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<LpOutcome, SessionError> {
        self.diag.farkas_ray = None;
        self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.diag.solve_pivots = 0;

        let _ = self.settle_pending_presolve_warm()?;

        let captured = std::mem::take(&mut self.diag.unrecorded_captures);
        if captured > 0 {
            clock.record(clock::CounterFamily::Scan, captured);
        }
        let before_counters = self.simplex.counters();
        let presolve_scale = std::mem::replace(&mut self.diag.presolve_baseline_scale, 1.0);
        self.diag.solve_baseline_scale = 1.0;
        let simplex_req = solve::Request::new(
            solve::Budget::new(solve::Pivots::new(request.pivots.get()))
                .with_work(request.work.as_cap()),
        )
        .with_cutoff(request.cutoff)
        .with_bound(direct::map_bound_eval_mode(request.bound_mode));

        let reduced_cost_capture = if !request.capture_reduced_costs.is_on() {
            verify::ReducedCostCapture::Off
        } else if let Some(cutoff) = rc_raw_cutoff {
            verify::ReducedCostCapture::FixingCutoff(cutoff)
        } else {
            verify::ReducedCostCapture::All
        };

        self.simplex.set_execution(self.nested_execution());
        let detailed = match direct::solve_session_detailed(
            &mut self.simplex,
            simplex_req,
            cancel,
            &self.lowered,
            direct::SessionSolveOptions {
                bound_mode: request.bound_mode,
                capture_primal: request.capture_primal,
                reduced_cost_capture,
            },
            clock,
        ) {
            Ok(res) => res,
            Err(err) => {
                self.diag.solve_pivots = self
                    .simplex
                    .counters()
                    .pivots
                    .saturating_sub(before_counters.pivots);
                self.diag.solve_baseline_scale =
                    self.simplex.last_solve_baseline_scale().max(presolve_scale);
                self.basis.basis_epoch.advance();
                self.basis.loaded_basis = None;
                self.diag.reduced_costs = None;
                return Err(err.into());
            }
        };

        let after_counters = self.simplex.counters();
        self.diag.solve_pivots = after_counters.pivots.saturating_sub(before_counters.pivots);
        self.diag.solve_baseline_scale =
            self.simplex.last_solve_baseline_scale().max(presolve_scale);
        if (after_counters.pivots != before_counters.pivots
            || after_counters.search.flips != before_counters.search.flips)
            && let Some(ref mut cur) = self.basis.loaded_basis
        {
            cur.alignment = BasisAlignment::Diverged;
        }

        match detailed.outcome {
            direct::DirectOutcome::Optimal {
                objective_approx,
                safe_bound,
                primal_dual_verified,
                primal,
            } => {
                self.diag.vertex_confirmation = detailed
                    .vertex_confirmation
                    .unwrap_or(solve::solution::VertexConfirmation::Confirmed);
                self.diag.reduced_costs = detailed.reduced_costs;

                Ok(LpOutcome::Optimal {
                    objective_approx,
                    safe_bound,
                    primal_dual_verified,
                    primal,
                })
            }
            direct::DirectOutcome::Infeasible { verified, margin } => {
                self.basis.loaded_basis = None;
                self.diag.reduced_costs = None;
                if verified && let Some(ref farkas) = detailed.farkas {
                    self.diag.farkas_ray = self.build_farkas_ray(farkas);
                }

                Ok(LpOutcome::Infeasible { verified, margin })
            }
            direct::DirectOutcome::Cutoff { safe_bound } => {
                self.basis.loaded_basis = None;
                self.diag.reduced_costs = None;

                Ok(LpOutcome::Cutoff { safe_bound })
            }
            direct::DirectOutcome::Unsolved { cause, bound } => {
                if matches!(cause, solve::Cause::Numerical(_)) {
                    self.basis.basis_epoch.advance();
                }
                self.basis.loaded_basis = None;
                self.diag.reduced_costs = None;

                Ok(LpOutcome::Unsolved { cause, bound })
            }
        }
    }

    /// Captures a reversible simplex trail mark before pushing node domain changes.
    pub fn mark(&self) -> simplex_session::trail::Mark {
        self.simplex.mark()
    }

    /// Rewinds simplex domain bounds back to `mark`.
    pub fn undo(&mut self, mark: simplex_session::trail::Mark) -> Result<(), SessionError> {
        self.diag.farkas_ray = None;
        self.diag.reduced_costs = None;
        self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.discard_pending_presolve_warm();
        self.simplex.undo(mark)?;

        Ok(())
    }

    /// Captures a single-slot hot-start hold over the current basis, factorization,
    /// and steepest-edge pricing weights.
    pub fn hold(&mut self) -> LpHold {
        self.basis.held_basis = self.basis.loaded_basis.clone();
        self.basis.held_basis_epoch = self.basis.basis_epoch;

        LpHold(self.simplex.hold())
    }

    /// Work that restoring a hold taken now and capturing the reached basis record: the resume's
    /// copies, the worst-case kept-row refill bound, and the capture's statuses, weights and cut
    /// references.
    pub fn restore_charge_sub_ticks(&self, weights: clock::FamilyWeights) -> u64 {
        let rows = u64::from(self.simplex.model().rows());
        let captured = u64::from(self.simplex.model().columns())
            .saturating_add(rows.saturating_mul(2))
            .saturating_add(util::sat_u64(self.cuts.cuts.len()));
        weights
            .charge_for(
                clock::CounterFamily::Engine,
                self.simplex
                    .resume_footprint()
                    .saturating_add(self.simplex.refill_bound()),
            )
            .saturating_add(weights.charge_for(clock::CounterFamily::Scan, captured))
    }

    /// Work a hold of the current state records, plus the worst-case kept-row refill bound
    /// covering a basis load or resume.
    pub fn hold_charge_sub_ticks(&self, weights: clock::FamilyWeights) -> u64 {
        weights.charge_for(
            clock::CounterFamily::Engine,
            self.simplex
                .hold_footprint()
                .saturating_add(self.simplex.refill_bound()),
        )
    }

    /// Records on `clock` the hold, resume and capture copies owed to the next [`Self::solve`].
    pub fn settle_owed(&mut self, clock: &mut clock::DetClock) {
        let captured = std::mem::take(&mut self.diag.unrecorded_captures);
        if captured > 0 {
            clock.record(clock::CounterFamily::Scan, captured);
        }
        self.simplex.settle_copies(clock);
    }

    /// Restores the basis, factorization, and pricing weights saved in `hold`.
    pub fn resume(&mut self, hold: &LpHold) -> Result<(), SessionError> {
        self.diag.farkas_ray = None;
        self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.discard_pending_presolve_warm();
        self.simplex.resume(&hold.0)?;
        self.basis.loaded_basis = self.basis.held_basis.clone();
        self.basis.basis_epoch = self.basis.held_basis_epoch;

        Ok(())
    }

    /// Tightens column `col`'s `side` bound to `value` on the active relaxation trail.
    pub fn tighten_column(
        &mut self,
        col: problem::column::Id,
        side: domain::Side,
        value: i64,
    ) -> Result<bound::Tightened, SessionError> {
        self.diag.farkas_ray = None;
        self.diag.reduced_costs = None;
        self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.discard_pending_presolve_warm();
        let sid = self
            .lowered
            .col_map
            .get(col.slot())
            .copied()
            .ok_or(SessionError::UnknownColumn { slot: col.slot() })?;
        let tightened = self.simplex.tighten(sid, side, value)?;

        Ok(tightened)
    }

    /// Tightens linear row `row_slot` on `side` to `value`.
    pub fn restrict_linear_row(
        &mut self,
        row_slot: usize,
        side: domain::Side,
        value: i64,
    ) -> Result<bound::Tightened, SessionError> {
        self.diag.farkas_ray = None;
        self.diag.reduced_costs = None;
        self.diag.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.discard_pending_presolve_warm();
        let rid = self
            .lowered
            .linear_row_map
            .get(row_slot)
            .copied()
            .flatten()
            .ok_or(SessionError::UnknownRow { slot: row_slot })?;
        let tightened = self.simplex.restrict(rid, side, value)?;
        self.row_origins.set_restricted();

        Ok(tightened)
    }

    /// Returns the live simplex column bounds for canonical `col`, if mapped.
    #[must_use]
    pub fn column_bounds(&self, col: problem::column::Id) -> Option<domain::Bounds> {
        let &sid = self.lowered.col_map.get(col.slot())?;

        self.simplex.bounds(bound::Target::Column(sid))
    }

    /// Returns the live simplex row bounds for canonical linear constraint `row_slot`, if mapped.
    #[must_use]
    pub fn linear_row_bounds(&self, row_slot: usize) -> Option<domain::Bounds> {
        let s_row = (*self.lowered.linear_row_map.get(row_slot)?)?;

        self.simplex.bounds(bound::Target::Row(s_row))
    }
}

/// Reads `primals` in canonical column order, or `None` when they do not cover `col_map` or hold a
/// non-finite value. A model without columns has the empty point.
fn map_finite_primals(col_map: &[simplex_model::column::Id], primals: &[f64]) -> Option<Vec<f64>> {
    if col_map.is_empty() != primals.is_empty() || !primals.iter().all(|v| v.is_finite()) {
        return None;
    }
    col_map
        .iter()
        .map(|cid| primals.get(cid.get() as usize).copied())
        .collect()
}

#[cfg(test)]
mod tests;
