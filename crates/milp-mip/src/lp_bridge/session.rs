//! Incremental LP relaxation session bridging search node domain changes,
//! scaled cutting-plane appends, basis snapshots, and verification boundaries.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use thiserror::Error;

use milp_core::{clock, domain, problem, row_origin};
use milp_exact::{number, value};
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{
    bound, counter, model as simplex_model, presolve as simplex_presolve,
    session as simplex_session, solve,
};

use crate::kernel::model;
use crate::lp_bridge::{basis, direct, row_scale, verify};
use crate::policy;

pub use super::session_cuts::{LpTableau, LpTableauBasic, LpTableauPosition, LpTableauRowOrigin};
pub(crate) use super::session_exact::{
    DirectLinearSystem, FarkasRay, FarkasRowOrigin, RhsAcc, rational_from_scaled_numerator,
};
#[cfg(test)]
pub(crate) use super::session_exact::{DyadicMultiplier, FarkasRayEntry};

/// Errors raised by incremental [`LpSession`] operations.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum SessionError {
    /// Model lowering or direct LP call failed.
    #[error("model lowering or solve failure: {error}")]
    Direct {
        /// Underlying lowering/solve error.
        #[from]
        error: direct::DirectError,
    },
    /// Basis restore operation failed.
    #[error("basis restore failure: {error}")]
    Basis {
        /// Underlying basis error.
        #[from]
        error: basis::BridgeBasisError,
    },
    /// Rational cut scaling failed.
    #[error("cut row scaling failure: {error}")]
    Scale {
        /// Underlying scaling error.
        #[from]
        error: row_scale::ScaleError,
    },
    /// Simplex domain bound mutation rejected an invalid endpoint or column.
    #[error("simplex bound update failed: {error}")]
    Bound {
        /// Underlying simplex bound error.
        #[from]
        error: bound::Error,
    },
    /// Simplex trail undo rejected an invalid mark.
    #[error("simplex trail unwind failed: {error}")]
    Trail {
        /// Underlying trail error.
        #[from]
        error: simplex_session::trail::Error,
    },
    /// Simplex hot-start hold resume rejected a stale or foreign hold.
    #[error("simplex hot-start resume failed: {error}")]
    Hold {
        /// Underlying hold error.
        #[from]
        error: simplex_session::hold::Error,
    },
    /// Appending a dynamic cutting plane was rejected by simplex rowset checks.
    #[error("simplex session rejected appended cutting plane")]
    CutRejected,
    /// Invalid MIP column identifier passed to bridge session.
    #[error("column slot {slot} is outside LP session mapping")]
    UnknownColumn {
        /// Unmapped column slot.
        slot: usize,
    },
    /// Invalid MIP linear row identifier passed to bridge session.
    #[error("linear row slot {slot} is not present in LP session")]
    UnknownRow {
        /// Unmapped row slot.
        slot: usize,
    },
    /// Objective activation failed.
    #[error("invalid objective level slot {slot}")]
    InvalidObjective {
        /// Requested level index.
        slot: usize,
    },
}

/// Metadata snapshot of one active dynamic cut row held by [`LpSession`].
pub(crate) struct ActiveDynamicCutRow<'a> {
    pub(crate) row_id: basis::DynamicRowId,
    pub(crate) terms: &'a [(problem::column::Id, i64)],
    pub(crate) range: domain::Range,
}

/// Per-solve request parameters governing budget, cutoff, and exactness boundary.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LpRequest {
    /// Simplex pivot ceiling.
    pub pivots: policy::PositiveCount,
    /// Deterministic [`clock::DetClock`] work limit.
    pub work: policy::DetBudget,
    /// Exact bound extraction mode (`SteeringOnly`, `Direct`, `Each`, `Asked`).
    pub bound_mode: policy::BoundEvalMode,
    /// Optional objective cutoff enabling exact early cutoff pruning.
    pub cutoff: Option<i64>,
    /// Whether an optimal LP solve also extracts exact nonbasic reduced costs.
    pub capture_reduced_costs: policy::Switch,
    /// Whether an optimal LP solve allocates and populates the primal iterate vector.
    pub capture_primal: policy::Switch,
}

impl LpRequest {
    /// Builds a relaxation request from [`policy::LpBridgePolicy`] defaults.
    #[must_use]
    pub const fn from_policy(lp_policy: &policy::LpBridgePolicy) -> Self {
        Self {
            pivots: lp_policy.max_node_pivots,
            work: lp_policy.node_work_cap,
            bound_mode: lp_policy.bound_evaluation,
            cutoff: None,
            capture_reduced_costs: policy::Switch::Off,
            capture_primal: policy::Switch::On,
        }
    }

    /// Sets an explicit objective cutoff.
    #[must_use]
    pub const fn with_cutoff(mut self, cutoff: Option<i64>) -> Self {
        self.cutoff = cutoff;
        self
    }

    /// Sets [`policy::BoundEvalMode`] (`SteeringOnly` for probes/dives, `Direct` for leaves).
    #[must_use]
    pub const fn with_bound_mode(mut self, mode: policy::BoundEvalMode) -> Self {
        self.bound_mode = mode;
        self
    }

    /// Enables or disables extraction of exact nonbasic reduced costs upon optimal settlement.
    #[must_use]
    pub const fn with_reduced_costs(mut self, capture: policy::Switch) -> Self {
        self.capture_reduced_costs = capture;
        self
    }

    /// Enables or disables extraction of the column primal iterate upon optimal settlement.
    #[must_use]
    pub const fn with_capture_primal(mut self, mode: policy::Switch) -> Self {
        self.capture_primal = mode;
        self
    }

    /// Overrides pivot and deterministic work caps cleanly.
    #[must_use]
    pub const fn with_budget(
        mut self,
        pivots: policy::PositiveCount,
        work: policy::DetBudget,
    ) -> Self {
        self.pivots = pivots;
        self.work = work;
        self
    }
}

/// Terminal or budgeted outcome from [`LpSession::solve`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum LpOutcome {
    /// LP solved to optimality.
    Optimal {
        /// Steering floating-point objective value.
        objective_approx: f64,
        /// Exact safe dual bound (`None` under [`policy::BoundEvalMode::SteeringOnly`]).
        safe_bound: Option<bound::Safe>,
        /// Whether full primal-dual verification succeeded.
        primal_dual_verified: bool,
        /// Primal iterate in canonical column order.
        primal: Vec<f64>,
    },
    /// LP proved infeasible with verified Farkas proof.
    Infeasible {
        /// Farkas verification status.
        verified: bool,
        /// Exact Farkas margin.
        margin: value::Value,
    },
    /// Exact lower bound strictly exceeded requested cutoff.
    Cutoff {
        /// Safe lower bound witnessing cutoff.
        safe_bound: bound::Safe,
    },
    /// LP terminated early due to budget, cancellation, or numerical trouble.
    Unsolved {
        /// Simplex stopping cause.
        cause: solve::Cause,
        /// Optional partial safe bound.
        bound: Option<bound::Safe>,
    },
}

impl LpOutcome {
    /// Returns `true` when the LP solve stopped solely due to pivot or work budget exhaustion.
    #[must_use]
    pub const fn is_budget_pause(&self) -> bool {
        matches!(
            self,
            Self::Unsolved {
                cause: solve::Cause::Budget,
                ..
            }
        )
    }
}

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
    pub(super) presolved: Box<simplex_presolve::Presolved>,
    pub(super) red_sess: simplex_session::Session,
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
    pub(super) dynamic_cuts: Vec<DynamicCutRow>,
    pub(super) dynamic_cut_index: BTreeMap<simplex_model::row::Id, usize>,
    pub(super) last_reduced_costs: Option<verify::RawReducedCostBundle>,
    pub(super) loaded_basis: Option<LoadedBasisCache>,
    pub(super) held_basis: Option<LoadedBasisCache>,
    pub(super) basis_epoch: BasisEpoch,
    pub(super) structure_epoch: StructureEpoch,
    pub(super) held_basis_epoch: BasisEpoch,
    pub(super) last_farkas_ray: Option<FarkasRay>,
    pub(super) base_row_origins: Option<Vec<Option<BaseRowOrigin>>>,
    pub(super) restricted_base_rows: bool,
    pub(super) presolve_warm_state: PresolveWarmState,
    pub(super) last_vertex_confirmation: solve::solution::VertexConfirmation,
    /// Dual simplex pivots executed during the latest [`Self::solve`] call.
    pub(super) last_solve_pivots: u64,
    /// Presolved LP sifting baseline multiplier captured for the next primary polish solve.
    pub(super) last_presolve_baseline_scale: f64,
    /// Full-matrix resolve baseline multiplier (`>= 1.0`) projecting a fast sifted solve.
    pub(super) last_solve_baseline_scale: f64,
    /// Entries basis captures and engine rebuilds touched since the last solve, recorded on that
    /// solve's clock.
    pub(super) unrecorded_captures: u64,
}

/// Terminal or paused status of the reduced presolved LP solve.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum PresolveWarmStatus {
    /// Reduced LP solve did not settle or pause on budget.
    #[default]
    NotSettled,
    /// Reduced LP reached optimality or proved infeasibility.
    Settled,
    /// Reduced LP stopped on `Cause::Budget` with a paused iterate available.
    BudgetPaused,
}

/// Outcome of attempting a bounded LP presolve warm start on [`LpSession`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PresolveWarmOutcome {
    /// Whether an uncrushed reduced basis was loaded onto `self.simplex`.
    pub(crate) applied_warm: bool,
    /// Dual simplex pivots executed while solving the reduced LP.
    pub(crate) red_pivots: u64,
    /// Deterministic work sub-ticks spent inside LP presolve (`Phase::Presolve`).
    pub(crate) presolve_sub_ticks: u64,
    /// Terminal or budget-paused status of the reduced presolved LP solve.
    pub(crate) status: PresolveWarmStatus,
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
            dynamic_cuts: Vec::new(),
            dynamic_cut_index: BTreeMap::new(),
            last_reduced_costs: None,
            loaded_basis: None,
            held_basis: None,
            basis_epoch: BasisEpoch::default(),
            structure_epoch: StructureEpoch::default(),
            held_basis_epoch: BasisEpoch::default(),
            last_farkas_ray: None,
            base_row_origins: None,
            restricted_base_rows: false,
            presolve_warm_state: PresolveWarmState::Untried,
            last_vertex_confirmation: solve::solution::VertexConfirmation::Confirmed,
            last_solve_pivots: 0,
            last_presolve_baseline_scale: 1.0,
            last_solve_baseline_scale: 1.0,
            unrecorded_captures: 0,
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

    /// Lowered model mapping shared with this session.
    #[must_use]
    pub fn lowered(&self) -> &Arc<direct::LoweredModel> {
        &self.lowered
    }

    /// Current column primal iterate values from the latest factored or stopped LP solve, if any.
    #[must_use]
    pub fn primal_iterate(&self) -> Option<Vec<f64>> {
        if let Some(iter) = self.simplex.iterate() {
            let mut primal = Vec::with_capacity(self.lowered.col_map.len());
            for &cid in &self.lowered.col_map {
                primal.push(iter.value(cid).unwrap_or(0.0));
            }

            return Some(primal);
        }

        if let PresolveWarmState::Pending(ref pending) = self.presolve_warm_state {
            return super::session_warm::uncrush_pending_iterate_primals(
                pending,
                &self.lowered.col_map,
            );
        }

        None
    }

    /// Returns `true` when an in-progress reduced presolve LP session is waiting to resume.
    #[must_use]
    pub(crate) fn has_pending_presolve_warm(&self) -> bool {
        matches!(self.presolve_warm_state, PresolveWarmState::Pending(_))
    }

    /// Discards any paused presolved LP session, marking warm-start as attempted.
    pub(crate) fn discard_pending_presolve_warm(&mut self) {
        if matches!(self.presolve_warm_state, PresolveWarmState::Pending(_)) {
            self.presolve_warm_state = PresolveWarmState::Attempted;
        }
    }

    /// Cumulative internal simplex performance counters.
    pub fn counters(&self) -> counter::Counters {
        self.simplex.counters()
    }

    /// Switches active minimization objective to level slot `obj_slot`.
    pub fn activate_objective(&mut self, obj_slot: usize) -> Result<(), SessionError> {
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.discard_pending_presolve_warm();
        let oid = self
            .lowered
            .objective_ids
            .get(obj_slot)
            .copied()
            .ok_or(SessionError::InvalidObjective { slot: obj_slot })?;
        self.simplex
            .activate(oid)
            .map_err(|_| SessionError::InvalidObjective { slot: obj_slot })
    }

    /// Captures a full simplex basis snapshot (including pricing weights) for warm re-solve ladders.
    pub(crate) fn snapshot(&self) -> simplex_snapshot::Snapshot {
        self.simplex.basis(simplex_snapshot::Weights::Keep)
    }

    /// Exact safe reduced costs captured from the latest optimal [`Self::solve`] when requested.
    #[must_use]
    pub fn last_reduced_costs(&self) -> Option<&verify::RawReducedCostBundle> {
        self.last_reduced_costs.as_ref()
    }

    pub(crate) fn take_reduced_costs(&mut self) -> Option<verify::RawReducedCostBundle> {
        self.last_reduced_costs.take()
    }

    /// Puts back reduced costs taken by [`Self::take_reduced_costs`], so a temporary re-solve
    /// that is rewound afterwards leaves the caller's cached reduced costs untouched.
    pub(crate) fn restore_reduced_costs(&mut self, saved: Option<verify::RawReducedCostBundle>) {
        self.last_reduced_costs = saved;
    }

    pub(crate) fn last_farkas_ray(&self) -> Option<&FarkasRay> {
        self.last_farkas_ray.as_ref()
    }

    /// Vertex confirmation classification from the latest [`Self::solve`].
    #[must_use]
    pub(crate) const fn last_vertex_confirmation(&self) -> solve::solution::VertexConfirmation {
        self.last_vertex_confirmation
    }

    /// Dual simplex pivots executed during the latest [`Self::solve`].
    #[must_use]
    pub const fn last_solve_pivots(&self) -> u64 {
        self.last_solve_pivots
    }

    /// Projects `actual_sub_ticks` from the latest solve onto an un-starved full-matrix baseline.
    #[must_use]
    pub(crate) fn last_solve_anchor_sub_ticks(&self, actual_sub_ticks: u64) -> u64 {
        if self.last_solve_baseline_scale > 1.0 && actual_sub_ticks > 0 {
            let scaled = (actual_sub_ticks as f64) * self.last_solve_baseline_scale;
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
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<LpOutcome, SessionError> {
        self.solve_with_rc_cutoff(request, None, cancel, clock)
    }

    /// Active monotonic basis epoch counter.
    #[must_use]
    pub const fn basis_epoch(&self) -> BasisEpoch {
        self.basis_epoch
    }

    /// Active monotonic structure epoch counter.
    #[must_use]
    pub const fn structure_epoch(&self) -> StructureEpoch {
        self.structure_epoch
    }

    /// Returns `true` when `loaded_basis` currently holds an aligned snapshot matching the live
    /// simplex basis partition.
    #[must_use]
    pub fn has_loaded_basis(&self) -> bool {
        self.loaded_basis
            .as_ref()
            .is_some_and(|cur| cur.alignment == BasisAlignment::Aligned)
    }

    /// Executes incremental dual simplex metered onto `clock`, optionally filtering extracted
    /// reduced costs against `rc_raw_cutoff` (`strict_rc_cutoff - offset`).
    pub(crate) fn solve_with_rc_cutoff(
        &mut self,
        request: LpRequest,
        rc_raw_cutoff: Option<&number::Rational>,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<LpOutcome, SessionError> {
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.last_solve_pivots = 0;

        if let PresolveWarmState::Pending(pending) =
            std::mem::replace(&mut self.presolve_warm_state, PresolveWarmState::Attempted)
            && pending.red_sess.counters().pivots > 0
            && self.loaded_basis.is_none()
            && self.dynamic_cuts.is_empty()
            && !self.restricted_base_rows
            && !self.simplex.is_optimal()
            && self.simplex.counters().pivots == 0
        {
            self.apply_pending_partial_basis(&pending);
        }

        let captured = std::mem::take(&mut self.unrecorded_captures);
        if captured > 0 {
            clock.record(clock::CounterFamily::Scan, captured);
        }
        let before_counters = self.simplex.counters();
        let presolve_scale = std::mem::replace(&mut self.last_presolve_baseline_scale, 1.0);
        self.last_solve_baseline_scale = 1.0;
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
                self.last_solve_pivots = self
                    .simplex
                    .counters()
                    .pivots
                    .saturating_sub(before_counters.pivots);
                self.last_solve_baseline_scale =
                    self.simplex.last_solve_baseline_scale().max(presolve_scale);
                self.basis_epoch.advance();
                self.loaded_basis = None;
                self.last_reduced_costs = None;
                return Err(err.into());
            }
        };

        let after_counters = self.simplex.counters();
        self.last_solve_pivots = after_counters.pivots.saturating_sub(before_counters.pivots);
        self.last_solve_baseline_scale =
            self.simplex.last_solve_baseline_scale().max(presolve_scale);
        if (after_counters.pivots != before_counters.pivots
            || after_counters.search.flips != before_counters.search.flips)
            && let Some(ref mut cur) = self.loaded_basis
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
                self.last_vertex_confirmation = detailed
                    .vertex_confirmation
                    .unwrap_or(solve::solution::VertexConfirmation::Confirmed);
                self.last_reduced_costs = detailed.reduced_costs;

                Ok(LpOutcome::Optimal {
                    objective_approx,
                    safe_bound,
                    primal_dual_verified,
                    primal,
                })
            }
            direct::DirectOutcome::Infeasible { verified, margin } => {
                self.loaded_basis = None;
                self.last_reduced_costs = None;
                if verified && let Some(ref farkas) = detailed.farkas {
                    self.last_farkas_ray = self.build_farkas_ray(farkas);
                }

                Ok(LpOutcome::Infeasible { verified, margin })
            }
            direct::DirectOutcome::Cutoff { safe_bound } => {
                self.loaded_basis = None;
                self.last_reduced_costs = None;

                Ok(LpOutcome::Cutoff { safe_bound })
            }
            direct::DirectOutcome::Unsolved { cause, bound } => {
                if matches!(cause, solve::Cause::Numerical(_)) {
                    self.basis_epoch.advance();
                }
                self.loaded_basis = None;
                self.last_reduced_costs = None;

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
        self.last_farkas_ray = None;
        self.last_reduced_costs = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.discard_pending_presolve_warm();
        self.simplex.undo(mark)?;

        Ok(())
    }

    /// Captures a single-slot hot-start hold over the current basis, factorization,
    /// and steepest-edge pricing weights.
    pub fn hold(&mut self) -> LpHold {
        self.held_basis = self.loaded_basis.clone();
        self.held_basis_epoch = self.basis_epoch;

        LpHold(self.simplex.hold())
    }

    /// Work that restoring a hold taken now and capturing the reached basis record: the resume's
    /// copies and the capture's statuses, weights and cut references.
    pub(crate) fn restore_charge_sub_ticks(&self, weights: clock::FamilyWeights) -> u64 {
        let rows = u64::from(self.simplex.model().rows());
        let captured = u64::from(self.simplex.model().columns())
            .saturating_add(rows.saturating_mul(2))
            .saturating_add(u64::try_from(self.dynamic_cuts.len()).unwrap_or(u64::MAX));
        weights
            .charge_for(
                clock::CounterFamily::Engine,
                self.simplex.resume_footprint(),
            )
            .saturating_add(weights.charge_for(clock::CounterFamily::Scan, captured))
    }

    /// Work a hold of the current state records, which also bounds a basis load's copies.
    pub(crate) fn hold_charge_sub_ticks(&self, weights: clock::FamilyWeights) -> u64 {
        weights.charge_for(clock::CounterFamily::Engine, self.simplex.hold_footprint())
    }

    /// Records on `clock` the hold, resume and capture copies owed to the next [`Self::solve`].
    pub(crate) fn settle_owed(&mut self, clock: &mut clock::DetClock) {
        let captured = std::mem::take(&mut self.unrecorded_captures);
        if captured > 0 {
            clock.record(clock::CounterFamily::Scan, captured);
        }
        self.simplex.settle_copies(clock);
    }

    /// Restores the basis, factorization, and pricing weights saved in `hold`.
    pub fn resume(&mut self, hold: &LpHold) -> Result<(), SessionError> {
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.discard_pending_presolve_warm();
        self.simplex.resume(&hold.0)?;
        self.loaded_basis = self.held_basis.clone();
        self.basis_epoch = self.held_basis_epoch;

        Ok(())
    }

    /// Tightens column `col`'s `side` bound to `value` on the active relaxation trail.
    pub fn tighten_column(
        &mut self,
        col: problem::column::Id,
        side: domain::Side,
        value: i64,
    ) -> Result<bound::Tightened, SessionError> {
        self.last_farkas_ray = None;
        self.last_reduced_costs = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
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
        self.last_farkas_ray = None;
        self.last_reduced_costs = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.discard_pending_presolve_warm();
        let rid = self
            .lowered
            .linear_row_map
            .get(row_slot)
            .copied()
            .flatten()
            .ok_or(SessionError::UnknownRow { slot: row_slot })?;
        let tightened = self.simplex.restrict(rid, side, value)?;
        self.restricted_base_rows = true;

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
