//! Incremental LP relaxation session bridging search node domain changes,
//! scaled cutting-plane appends, basis snapshots, and verification boundaries.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Zero as _};
use thiserror::Error;

use milp_core::{clock, domain, problem, row_origin};
use milp_exact::{dixon, linear, number, value};
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{
    bound, cert, counter, model as simplex_model, policy as simplex_policy,
    presolve as simplex_presolve, session as simplex_session, solve,
};

use crate::kernel::model;
use crate::lp_bridge::{basis, direct, row_scale, verify};
use crate::policy;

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
enum DynamicCutScope {
    Global,
    NodeLocal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BaseRowOrigin {
    Linear(usize),
    Card(usize),
}

/// Origin of a live simplex row: a base linear row, a cardinality row, or an active dynamic cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowSource {
    Linear(usize),
    Card(usize),
    Dynamic(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FarkasRowOrigin {
    LinearRow(usize),
    CardinalityRow(usize),
    GlobalCut {
        terms: Vec<(problem::column::Id, i64)>,
        range: domain::Range,
    },
    NodeLocal {
        terms: Vec<(problem::column::Id, i64)>,
        range: domain::Range,
    },
}

/// Compact dyadic Farkas row multiplier `numerator * 2^-exponent` in MIP model units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DyadicMultiplier {
    pub(crate) numerator: i64,
    pub(crate) exponent: i16,
}

impl DyadicMultiplier {
    /// Converts a simplex [`bound::Multiplier`] into a normalized non-zero [`DyadicMultiplier`].
    pub(crate) fn from_simplex(mult: bound::Multiplier) -> Option<Self> {
        let num = mult.numerator();
        if num == 0 || mult.exponent().unsigned_abs() > 1024 {
            return None;
        }
        let tz = num.trailing_zeros();
        let numerator = num >> tz;
        let exp_i32 = i32::from(mult.exponent()).checked_sub(i32::try_from(tz).ok()?)?;
        let exponent = i16::try_from(exp_i32).ok()?;
        Some(Self {
            numerator,
            exponent,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FarkasRayEntry {
    pub origin: FarkasRowOrigin,
    pub multiplier: DyadicMultiplier,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FarkasRay {
    pub entries: Vec<FarkasRayEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DynamicCutRow {
    row: simplex_model::row::Id,
    active: bool,
    scope: DynamicCutScope,
    row_ref: Option<row_origin::RowRef>,
    terms: Vec<(problem::column::Id, i64)>,
    range: domain::Range,
}

/// Opaque single-slot hot-start receipt captured by [`LpSession::hold`].
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LpHold(simplex_session::hold::Hold);

/// Tracks whether bounded LP presolve warm-start has already been attempted on this session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum PresolveWarmState {
    #[default]
    Untried,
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

    fn advance(&mut self) {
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

    fn advance(&mut self) {
        self.0 = self.0.saturating_add(1);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BasisAlignment {
    Aligned,
    Diverged,
}

#[derive(Clone, Debug, PartialEq)]
struct LoadedBasisCache {
    state: basis::BasisState,
    basis_epoch: BasisEpoch,
    structure_epoch: StructureEpoch,
    alignment: BasisAlignment,
}

/// Stateful incremental dual simplex relaxation session for branch-and-bound nodes.
#[non_exhaustive]
pub struct LpSession {
    lowered: Arc<direct::LoweredModel>,
    simplex: simplex_session::Session,
    policy: policy::LpBridgePolicy,
    dynamic_cuts: Vec<DynamicCutRow>,
    dynamic_cut_index: BTreeMap<simplex_model::row::Id, usize>,
    last_reduced_costs: Option<verify::RawReducedCostBundle>,
    loaded_basis: Option<LoadedBasisCache>,
    held_basis: Option<LoadedBasisCache>,
    basis_epoch: BasisEpoch,
    structure_epoch: StructureEpoch,
    crossed_bound: Option<(usize, value::Value)>,
    held_crossed_bound: Option<(usize, value::Value)>,
    held_basis_epoch: BasisEpoch,
    last_farkas_ray: Option<FarkasRay>,
    base_row_origins: Option<Vec<Option<BaseRowOrigin>>>,
    restricted_base_rows: bool,
    presolve_warm_state: PresolveWarmState,
    last_vertex_confirmation: solve::solution::VertexConfirmation,
    /// Dual simplex pivots executed during the latest [`Self::solve`] call.
    last_solve_pivots: u64,
    /// Presolved LP sifting baseline multiplier captured for the next primary polish solve.
    last_presolve_baseline_scale: f64,
    /// Full-matrix resolve baseline multiplier (`>= 1.0`) projecting a fast sifted solve.
    last_solve_baseline_scale: f64,
    /// Entries basis captures and engine rebuilds touched since the last solve, recorded on that
    /// solve's clock.
    unrecorded_captures: u64,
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
            crossed_bound: None,
            held_crossed_bound: None,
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
        let iter = self.simplex.iterate()?;
        let mut primal = Vec::with_capacity(self.lowered.col_map.len());
        for &cid in &self.lowered.col_map {
            primal.push(iter.value(cid).unwrap_or(0.0));
        }

        Some(primal)
    }

    /// Cumulative internal simplex performance counters.
    pub fn counters(&self) -> counter::Counters {
        self.simplex.counters()
    }

    /// Switches active minimization objective to level slot `obj_slot`.
    pub fn activate_objective(&mut self, obj_slot: usize) -> Result<(), SessionError> {
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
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

    /// Rebuilds the simplex engine for the re-solve `pass`, keeping the active objective and, for
    /// a warm pass, loading `warm_snapshot` (or the session's current basis when `None`). Returns
    /// `false`, leaving the session unchanged, when that basis does not load. Only for a session
    /// without dynamic cuts or bound changes. The rebuild scans the model and the basis copy, both
    /// recorded on the next [`Self::solve`]'s clock.
    pub(crate) fn reseat(
        &mut self,
        pass: simplex_policy::Polish,
        warm_snapshot: Option<&simplex_snapshot::Snapshot>,
    ) -> Result<bool, SessionError> {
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
            SessionError::InvalidObjective {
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
        self.crossed_bound = None;
        self.presolve_warm_state = PresolveWarmState::Untried;
        self.last_reduced_costs = None;
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.last_presolve_baseline_scale = 1.0;
        self.last_solve_baseline_scale = 1.0;

        Ok(true)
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
        request: LpRequest,
        active_obj_slot: usize,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<PresolveWarmOutcome, SessionError> {
        if self.presolve_warm_state == PresolveWarmState::Attempted
            || self.loaded_basis.is_some()
            || !self.dynamic_cuts.is_empty()
            || self.restricted_base_rows
            || self.simplex.is_optimal()
            || self.simplex.counters().pivots > 0
        {
            return Ok(PresolveWarmOutcome::default());
        }
        self.presolve_warm_state = PresolveWarmState::Attempted;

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
                return Ok(PresolveWarmOutcome {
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
            return Ok(PresolveWarmOutcome {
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
                return Ok(PresolveWarmOutcome {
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
                return Ok(PresolveWarmOutcome {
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
                    .ok_or(SessionError::InvalidObjective {
                        slot: active_obj_slot,
                    })?;
                red_sess
                    .activate(oid)
                    .map_err(|_| SessionError::InvalidObjective {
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
                        return Ok(PresolveWarmOutcome {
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
                return Ok(PresolveWarmOutcome {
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
            return Ok(PresolveWarmOutcome {
                applied_warm: false,
                red_pivots,
                presolve_sub_ticks: pre_spent,
            });
        };
        if self.simplex.load(&uncrushed).is_err() {
            return Ok(PresolveWarmOutcome {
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

        Ok(PresolveWarmOutcome {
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
    ) -> Result<Option<bound::Safe>, SessionError> {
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

    /// Returns `true` when `loaded_basis` currently tracks a valid cached basis at the live epochs.
    #[must_use]
    pub fn has_loaded_basis(&self) -> bool {
        self.loaded_basis.as_ref().is_some_and(|cur| {
            cur.basis_epoch == self.basis_epoch && cur.structure_epoch == self.structure_epoch
        })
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

        // Tier 0 (`O(1)` incremental contradiction guard): exit immediately without touching
        // LU or simplex arrays if any trailed column tightening crossed bounds.
        if let Some((_, margin)) = self.crossed_bound {
            self.last_reduced_costs = None;
            return Ok(LpOutcome::Infeasible {
                verified: true,
                margin,
            });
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
        self.simplex.undo(mark)?;
        let new_len = self.simplex.trail_len();
        if self.crossed_bound.is_some_and(|(len, _)| len >= new_len) {
            self.crossed_bound = None;
        }

        Ok(())
    }

    /// Captures a single-slot hot-start hold over the current basis, factorization,
    /// and steepest-edge pricing weights.
    pub fn hold(&mut self) -> LpHold {
        self.held_basis = self.loaded_basis.clone();
        self.held_crossed_bound = self.crossed_bound;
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
        self.simplex.resume(&hold.0)?;
        self.loaded_basis = self.held_basis.clone();
        self.crossed_bound = self.held_crossed_bound;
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
        let sid = self
            .lowered
            .col_map
            .get(col.slot())
            .copied()
            .ok_or(SessionError::UnknownColumn { slot: col.slot() })?;
        let pre_bounds = self.simplex.bounds(bound::Target::Column(sid));
        let tightened = self.simplex.tighten(sid, side, value)?;
        match tightened {
            bound::Tightened::Applied | bound::Tightened::Unchanged => {}
            bound::Tightened::Empty => {
                if self.crossed_bound.is_none() {
                    let gap = pre_bounds
                        .map(|b| match side {
                            domain::Side::Lower => {
                                i128::from(value).saturating_sub(i128::from(b.upper()))
                            }
                            domain::Side::Upper => {
                                i128::from(b.lower()).saturating_sub(i128::from(value))
                            }
                        })
                        .unwrap_or(1)
                        .max(1);
                    self.crossed_bound =
                        Some((self.simplex.trail_len(), value::Value::from_i128(gap)));
                }
            }
        }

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
        let rid = self
            .lowered
            .linear_row_map
            .get(row_slot)
            .copied()
            .flatten()
            .ok_or(SessionError::UnknownRow { slot: row_slot })?;
        let tightened = self.simplex.restrict(rid, side, value)?;
        if tightened == bound::Tightened::Empty && self.crossed_bound.is_none() {
            self.crossed_bound = Some((self.simplex.trail_len(), value::Value::from_i128(1)));
        }
        self.restricted_base_rows = true;

        Ok(tightened)
    }

    /// Appends an already integer-validated branch-local row into the active relaxation.
    pub fn append_integer_row(
        &mut self,
        terms: &[(problem::column::Id, i64)],
        range: domain::Range,
    ) -> Result<basis::DynamicRowId, SessionError> {
        self.append_scoped_integer_row(terms, range, DynamicCutScope::NodeLocal)
    }

    /// Appends a globally valid integer row (e.g. a lazy constraint) that persists across
    /// node-local dynamic cut unwinds.
    pub fn append_global_integer_row(
        &mut self,
        terms: &[(problem::column::Id, i64)],
        range: domain::Range,
    ) -> Result<basis::DynamicRowId, SessionError> {
        self.append_scoped_integer_row(terms, range, DynamicCutScope::Global)
    }

    fn append_scoped_integer_row(
        &mut self,
        terms: &[(problem::column::Id, i64)],
        range: domain::Range,
        scope: DynamicCutScope,
    ) -> Result<basis::DynamicRowId, SessionError> {
        let mapped = terms
            .iter()
            .map(|&(col, coeff)| {
                let sid = self
                    .lowered
                    .col_map
                    .get(col.slot())
                    .copied()
                    .ok_or(SessionError::UnknownColumn { slot: col.slot() })?;
                Ok((sid, coeff))
            })
            .collect::<Result<Vec<_>, SessionError>>()?;
        let simplex_terms =
            simplex_model::term::Terms::from_values(mapped).map_err(direct::DirectError::from)?;
        let rid = self
            .simplex
            .append_row(simplex_terms, range)
            .map_err(|_| SessionError::CutRejected)?;
        let idx = self.dynamic_cuts.len();
        self.dynamic_cuts.push(DynamicCutRow {
            row: rid,
            active: true,
            scope,
            row_ref: None,
            terms: terms.to_vec(),
            range,
        });
        self.dynamic_cut_index.insert(rid, idx);
        self.structure_epoch.advance();
        self.loaded_basis = None;
        self.held_basis = None;
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;

        Ok(basis::DynamicRowId::from_simplex(rid))
    }

    /// Appends a batch of integer-validated branch-local rows into the active relaxation with
    /// a single workspace expansion and refactorization.
    ///
    /// Returns one slot per entry in `rows`: accepted cuts yield `Some(id)`, while cuts rejected
    /// by simplex rowset checks yield `None`. Column mapping or term validation failures return
    /// `Err` without mutating the session.
    pub(crate) fn append_integer_rows(
        &mut self,
        rows: &[(&[(problem::column::Id, i64)], domain::Range)],
    ) -> Result<Vec<Option<basis::DynamicRowId>>, SessionError> {
        self.append_scoped_integer_rows(rows, DynamicCutScope::NodeLocal)
    }

    /// Appends a batch of globally valid integer rows into the active relaxation with a single
    /// workspace expansion and refactorization.
    pub(crate) fn append_global_integer_rows(
        &mut self,
        rows: &[(&[(problem::column::Id, i64)], domain::Range)],
    ) -> Result<Vec<Option<basis::DynamicRowId>>, SessionError> {
        self.append_scoped_integer_rows(rows, DynamicCutScope::Global)
    }

    fn append_scoped_integer_rows(
        &mut self,
        rows: &[(&[(problem::column::Id, i64)], domain::Range)],
        scope: DynamicCutScope,
    ) -> Result<Vec<Option<basis::DynamicRowId>>, SessionError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }

        let mut prepared = Vec::with_capacity(rows.len());
        for (orig_idx, &(terms, range)) in rows.iter().enumerate() {
            let mapped = terms
                .iter()
                .map(|&(col, coeff)| {
                    let sid = self
                        .lowered
                        .col_map
                        .get(col.slot())
                        .copied()
                        .ok_or(SessionError::UnknownColumn { slot: col.slot() })?;
                    Ok((sid, coeff))
                })
                .collect::<Result<Vec<_>, SessionError>>()?;
            let simplex_terms = simplex_model::term::Terms::from_values(mapped)
                .map_err(direct::DirectError::from)?;
            prepared.push((orig_idx, simplex_terms, range));
        }

        let mut out = vec![None; rows.len()];
        let rids = loop {
            if prepared.is_empty() {
                return Ok(out);
            }
            match self.simplex.append_rows(
                prepared
                    .iter()
                    .map(|(_, terms, range)| (terms.clone(), *range)),
                simplex_session::rowset::Charge::Batch,
            ) {
                Ok(ids) => break ids,
                Err(simplex_session::rowset::BatchError::Refused { at, .. }) => {
                    if at < prepared.len() {
                        let _ = prepared.remove(at);
                    } else {
                        return Err(SessionError::CutRejected);
                    }
                }
                Err(_) => return Err(SessionError::CutRejected),
            }
        };

        for ((orig_idx, _, range), rid) in prepared.into_iter().zip(rids) {
            let terms = rows.get(orig_idx).map_or(&[][..], |&(terms, _)| terms);
            let idx = self.dynamic_cuts.len();
            self.dynamic_cuts.push(DynamicCutRow {
                row: rid,
                active: true,
                scope,
                row_ref: None,
                terms: terms.to_vec(),
                range,
            });
            self.dynamic_cut_index.insert(rid, idx);
            if let Some(slot) = out.get_mut(orig_idx) {
                *slot = Some(basis::DynamicRowId::from_simplex(rid));
            }
        }
        self.structure_epoch.advance();
        self.loaded_basis = None;
        self.held_basis = None;
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;

        Ok(out)
    }

    /// Associates origin reference `rref` with dynamic cut row `id`.
    pub(crate) fn set_dynamic_cut_ref(
        &mut self,
        id: basis::DynamicRowId,
        rref: row_origin::RowRef,
    ) {
        let target = id.into_simplex();
        if let Some(&idx) = self.dynamic_cut_index.get(&target)
            && let Some(entry) = self.dynamic_cuts.get_mut(idx)
        {
            entry.row_ref = Some(rref);
        }
    }

    /// Returns origin references aligned to this session's dynamic row slots
    /// (`base_rows..rows`), yielding `None` for inactive or untagged rows.
    #[must_use]
    pub(crate) fn active_dynamic_cut_refs(&self) -> Vec<Option<row_origin::RowRef>> {
        self.dynamic_cuts
            .iter()
            .map(|entry| if entry.active { entry.row_ref } else { None })
            .collect()
    }

    /// Scales a rational cut cleanly via [`row_scale::scale_rational_row`] and
    /// appends it to the active relaxation, returning the created [`basis::DynamicRowId`] handle.
    pub fn append_scaled_cut(
        &mut self,
        terms: &[(problem::column::Id, BigRational)],
        lower: Option<&BigRational>,
        upper: Option<&BigRational>,
    ) -> Result<basis::DynamicRowId, SessionError> {
        let scaled =
            row_scale::scale_rational_row(terms, lower, upper, self.policy.row_scale_max_shift)?;

        self.append_integer_row(&scaled.terms, scaled.range)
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

    /// Extracts floating-point dual multipliers for canonical linear rows in model order.
    pub(crate) fn row_duals(&mut self, prob: &problem::Problem) -> Option<Vec<f64>> {
        let tab = self.simplex.tableau()?;
        let mut linear_idx = 0_usize;
        let mut duals = Vec::with_capacity(self.lowered.linear_row_map.len());
        for (_, con) in prob.constraints().iter() {
            if matches!(con.kind(), problem::constraint::ConstraintKind::Linear(_)) {
                let dual = self
                    .lowered
                    .linear_row_map
                    .get(linear_idx)
                    .copied()
                    .flatten()
                    .and_then(|sr| tab.dual(sr))
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0);
                duals.push(dual);
                linear_idx = linear_idx.saturating_add(1);
            }
        }

        Some(duals)
    }

    /// Captures a read/inverse-row tableau view over the current settled basis, mapping all
    /// simplex IDs cleanly back to canonical MIP problem and dynamic cut identifiers.
    pub fn tableau(&mut self, prob: &problem::Problem) -> Option<LpTableau<'_>> {
        let num_s_cols = usize::try_from(self.lowered.simplex_model.columns()).unwrap_or(0);
        let num_s_rows = usize::try_from(self.simplex.model().rows()).unwrap_or(0);

        let mut s_col_to_mip = vec![None; num_s_cols];
        for (col_id, _) in prob.columns().iter() {
            if let Some(&sc) = self.lowered.col_map.get(col_id.slot())
                && let Some(dst) =
                    s_col_to_mip.get_mut(usize::try_from(sc.get()).unwrap_or(usize::MAX))
            {
                *dst = Some(col_id);
            }
        }

        let mut s_row_to_origin = vec![None; num_s_rows];
        let mut linear_idx = 0_usize;
        let mut card_idx = 0_usize;
        for (cid, con) in prob.constraints().iter() {
            match con.kind() {
                problem::constraint::ConstraintKind::Linear(_) => {
                    if let Some(Some(sr)) = self.lowered.linear_row_map.get(linear_idx).copied()
                        && let Some(dst) =
                            s_row_to_origin.get_mut(usize::try_from(sr.get()).unwrap_or(usize::MAX))
                    {
                        *dst = Some((sr, LpTableauRowOrigin::Problem(cid)));
                    }
                    linear_idx = linear_idx.saturating_add(1);
                }
                problem::constraint::ConstraintKind::Cardinality(_) => {
                    if let Some(Some(sr)) = self.lowered.card_row_map.get(card_idx).copied()
                        && let Some(dst) =
                            s_row_to_origin.get_mut(usize::try_from(sr.get()).unwrap_or(usize::MAX))
                    {
                        *dst = Some((sr, LpTableauRowOrigin::Problem(cid)));
                    }
                    card_idx = card_idx.saturating_add(1);
                }
                _ => {}
            }
        }
        for entry in &self.dynamic_cuts {
            if !entry.active {
                continue;
            }
            let sr = entry.row;
            if let Some(dst) =
                s_row_to_origin.get_mut(usize::try_from(sr.get()).unwrap_or(usize::MAX))
            {
                *dst = Some((
                    sr,
                    LpTableauRowOrigin::Dynamic(basis::DynamicRowId::from_simplex(sr)),
                ));
            }
        }

        let col_map = &self.lowered.col_map;
        let tab = self.simplex.tableau()?;
        let mut col_statuses = vec![None; prob.columns().len()];
        for (slot, dst) in col_statuses.iter_mut().enumerate() {
            *dst = col_map
                .get(slot)
                .and_then(|&sc| tab.status(sc))
                .map(basis::BasisStatus::from_simplex);
        }

        let mut constraint_row_statuses = vec![None; prob.constraints().len()];
        let mut dynamic_row_statuses = Vec::new();
        for (sr, orig) in s_row_to_origin.iter().flatten().copied() {
            match orig {
                LpTableauRowOrigin::Problem(cid) => {
                    if let Some(dst) = constraint_row_statuses.get_mut(cid.slot()) {
                        *dst = tab.row_status(sr).map(basis::BasisStatus::from_simplex);
                    }
                }
                LpTableauRowOrigin::Dynamic(dyn_id) => {
                    if let Some(st) = tab.row_status(sr) {
                        dynamic_row_statuses.push((dyn_id, basis::BasisStatus::from_simplex(st)));
                    }
                }
            }
        }

        Some(LpTableau {
            tab,
            s_col_to_mip,
            s_row_to_origin,
            col_statuses,
            constraint_row_statuses,
            dynamic_row_statuses,
        })
    }

    /// Returns the number of rows in the underlying simplex basis (`m`).
    #[must_use]
    pub(crate) fn basic_row_count(&self) -> usize {
        usize::try_from(self.simplex.model().rows()).unwrap_or(usize::MAX)
    }

    /// Returns `true` once at least one simplex solve has run on this session so its basis
    /// partition corresponds to a real LP iterate rather than an untouched cold slack basis.
    #[must_use]
    pub(crate) fn has_settled_basis(&self) -> bool {
        self.simplex.counters().solves > 0
    }

    /// Iterates over currently basic structural MIP column identifiers (`O(m)`).
    pub(crate) fn basic_mip_columns(&self) -> impl Iterator<Item = problem::column::Id> + '_ {
        let col_count = self.lowered.col_map.len();
        self.simplex.basic_columns().filter_map(move |sid| {
            let idx = sid.get();
            let slot = usize::try_from(idx).ok()?;
            debug_assert_eq!(self.lowered.col_map.get(slot), Some(&sid));
            (slot < col_count).then(|| problem::column::Id::new(idx))
        })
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
        self.loaded_basis = Some(LoadedBasisCache {
            state: captured.clone(),
            basis_epoch: self.basis_epoch,
            structure_epoch: self.structure_epoch,
            alignment: BasisAlignment::Aligned,
        });

        captured
    }

    /// Loads `state` onto the underlying simplex session.
    pub fn load_basis(&mut self, state: &basis::BasisState) -> Result<(), SessionError> {
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        if self.loaded_basis.as_ref().is_some_and(|cur| {
            cur.alignment == BasisAlignment::Aligned
                && cur.basis_epoch == self.basis_epoch
                && cur.structure_epoch == self.structure_epoch
                && cur.state.ptr_eq(state)
        }) {
            return Ok(());
        }
        self.basis_epoch.advance();
        if let Err(err) = state.apply(&mut self.simplex) {
            self.loaded_basis = None;
            return Err(err.into());
        }
        self.loaded_basis = Some(LoadedBasisCache {
            state: state.clone(),
            basis_epoch: self.basis_epoch,
            structure_epoch: self.structure_epoch,
            alignment: BasisAlignment::Aligned,
        });

        Ok(())
    }

    /// Loads `state` onto the underlying simplex session, adapting basis statuses deterministically
    /// when dynamic cut counts or row lineage differ.
    pub fn load_basis_or_adapt(&mut self, state: &basis::BasisState) -> Result<(), SessionError> {
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        if self.loaded_basis.as_ref().is_some_and(|cur| {
            cur.alignment == BasisAlignment::Aligned
                && cur.basis_epoch == self.basis_epoch
                && cur.structure_epoch == self.structure_epoch
                && cur.state.ptr_eq(state)
        }) {
            return Ok(());
        }
        self.basis_epoch.advance();
        let dst_cut_refs = self.active_dynamic_cut_refs();
        match basis::apply_or_adapt_tracked(state, &self.lowered, &mut self.simplex, &dst_cut_refs)
        {
            Ok(true) => {
                self.loaded_basis = Some(LoadedBasisCache {
                    state: state.clone(),
                    basis_epoch: self.basis_epoch,
                    structure_epoch: self.structure_epoch,
                    alignment: BasisAlignment::Aligned,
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

    /// Converts a proven [`LpOutcome`] into a transferable [`basis::AuxSettlement`]
    /// if terminal (`Optimal`, `Infeasible`, or `Cutoff`), or `None` if `Unsolved`.
    #[must_use]
    pub fn build_aux_settlement(
        &self,
        outcome: &LpOutcome,
        work_sub_ticks: u64,
    ) -> Option<basis::AuxSettlement> {
        let basis_state = basis::BasisState::capture(&self.simplex, basis::CaptureWeights::Include)
            .with_cut_refs(self.active_dynamic_cut_refs());
        let settled = match outcome {
            LpOutcome::Optimal {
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
            LpOutcome::Infeasible {
                verified: true,
                margin,
            } => basis::SettledOutcome::Infeasible { margin: *margin },
            LpOutcome::Infeasible {
                verified: false, ..
            }
            | LpOutcome::Unsolved { .. } => {
                return None;
            }
            LpOutcome::Cutoff { safe_bound } => {
                basis::SettledOutcome::Cutoff { bound: *safe_bound }
            }
        };

        Some(basis::AuxSettlement::new(
            settled,
            basis_state,
            work_sub_ticks,
        ))
    }

    /// Returns a checkpoint mark over dynamic cutting planes appended to this session.
    #[must_use]
    pub fn dynamic_cut_mark(&self) -> usize {
        self.dynamic_cuts.len()
    }

    /// Deactivates the specified dynamic cutting planes in place (including interior rows),
    /// compacting inactive dynamic rows once they reach a proportional fraction of base model
    /// rows (or immediately when `milp-simplex` reports `DeactivationError::Unrepresentable`).
    ///
    /// Compaction rebuilds the underlying simplex session at [`direct::LoweredModel`] column and base-row
    /// bounds (clearing any [`Self::tighten_column`] or [`Self::restrict_linear_row`] updates,
    /// invalidating prior [`Self::mark`] handles, and shrinking [`Self::dynamic_cut_mark`] to the
    /// surviving cut count), while preserving the active objective, surviving dynamic cuts, and
    /// pool row references. Callers detect compaction via `dynamic_cut_mark() < mark_before` and
    /// re-apply active node/level bounds afterward.
    pub(crate) fn deactivate_dynamic_cuts(
        &mut self,
        ids: &[basis::DynamicRowId],
    ) -> Result<(), SessionError> {
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        if ids.is_empty() {
            return Ok(());
        }

        let requested: BTreeSet<simplex_model::row::Id> =
            ids.iter().map(|&id| id.into_simplex()).collect();
        let to_deactivate: Vec<simplex_model::row::Id> = self
            .dynamic_cuts
            .iter()
            .filter(|entry| entry.active && requested.contains(&entry.row))
            .map(|entry| entry.row)
            .collect();
        self.deactivate_and_maybe_compact(&to_deactivate, 0)
    }

    /// Deactivates every node-local dynamic cutting plane appended at or after `mark` (preserving
    /// globally valid lazy cuts), compacting inactive dynamic rows once they reach a proportional
    /// fraction of base model rows (or immediately on `DeactivationError::Unrepresentable`).
    ///
    /// Unwind any outer `undo(mark)` box marks pushed after row additions first. When compaction
    /// runs, it rebuilds the underlying simplex session at [`direct::LoweredModel`] column and base-row
    /// bounds (clearing any [`Self::tighten_column`] or [`Self::restrict_linear_row`] updates,
    /// invalidating prior [`Self::mark`] handles, and shrinking [`Self::dynamic_cut_mark`] to the
    /// surviving cut count), while preserving the active objective, surviving cuts, and pool row
    /// references. Callers detect compaction via `dynamic_cut_mark() < mark_before` and re-apply
    /// active node/level bounds afterward.
    pub fn deactivate_dynamic_cuts_since(&mut self, mark: usize) -> Result<(), SessionError> {
        self.last_farkas_ray = None;
        self.last_vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        let Some(slice) = self.dynamic_cuts.get(mark..) else {
            return Ok(());
        };
        let to_deactivate: Vec<simplex_model::row::Id> = slice
            .iter()
            .filter(|entry| entry.active && entry.scope == DynamicCutScope::NodeLocal)
            .map(|entry| entry.row)
            .collect();
        self.deactivate_and_maybe_compact(&to_deactivate, mark)
    }

    fn deactivate_and_maybe_compact(
        &mut self,
        to_deactivate: &[simplex_model::row::Id],
        start_idx: usize,
    ) -> Result<(), SessionError> {
        if !to_deactivate.is_empty() {
            match self.simplex.deactivate(to_deactivate) {
                Ok(_) => {
                    let dropped: BTreeSet<simplex_model::row::Id> =
                        to_deactivate.iter().copied().collect();
                    if let Some(slice) = self.dynamic_cuts.get_mut(start_idx..) {
                        for entry in slice {
                            if dropped.contains(&entry.row) {
                                entry.active = false;
                            }
                        }
                    }
                    self.last_reduced_costs = None;
                    self.structure_epoch.advance();
                    self.loaded_basis = None;
                    self.held_basis = None;
                }
                Err(simplex_model::row::DeactivationError::Unrepresentable { .. }) => {
                    return self.compact_dynamic_cuts(to_deactivate, start_idx);
                }
                Err(_) => return Err(SessionError::CutRejected),
            }
        }

        self.compact_inactive_dynamic_cuts_if_needed()
    }

    fn compact_inactive_dynamic_cuts_if_needed(&mut self) -> Result<(), SessionError> {
        let inactive_count = self
            .dynamic_cuts
            .iter()
            .filter(|entry| !entry.active)
            .count();
        let compact_threshold = usize::try_from(self.lowered.simplex_model.rows())
            .unwrap_or(0)
            .div_ceil(4)
            .max(16);
        if inactive_count >= compact_threshold {
            self.compact_dynamic_cuts(&[], self.dynamic_cuts.len())?;
        }

        Ok(())
    }

    fn compact_dynamic_cuts(
        &mut self,
        extra_drop: &[simplex_model::row::Id],
        drop_start_idx: usize,
    ) -> Result<(), SessionError> {
        let active_obj = self.simplex.active_objective();
        let dropped: BTreeSet<simplex_model::row::Id> = extra_drop.iter().copied().collect();
        let cut_scan = u64::try_from(self.dynamic_cuts.len()).unwrap_or(u64::MAX);
        let compact_scan = self.simplex.model().nonzeros().saturating_add(cut_scan);

        let is_kept = |idx: usize, entry: &DynamicCutRow| {
            entry.active && !(idx >= drop_start_idx && dropped.contains(&entry.row))
        };

        if let Ok(rebuilt) = self
            .simplex
            .rebuild(extra_drop, simplex_session::snapshot::Weights::Keep)
        {
            let (mut fresh_simplex, renumbering) = rebuilt.into_parts();
            fresh_simplex
                .activate(active_obj)
                .map_err(|_| SessionError::CutRejected)?;

            let mut kept_cuts = Vec::new();
            for (idx, entry) in self.dynamic_cuts.iter().enumerate() {
                if is_kept(idx, entry) {
                    let new_row = renumbering
                        .get(entry.row)
                        .ok_or(SessionError::CutRejected)?;
                    let mut cloned = entry.clone();
                    cloned.row = new_row;
                    kept_cuts.push(cloned);
                }
            }

            let mut new_index = BTreeMap::new();
            for (idx, entry) in kept_cuts.iter().enumerate() {
                new_index.insert(entry.row, idx);
            }

            self.simplex = fresh_simplex;
            self.dynamic_cuts = kept_cuts;
            self.dynamic_cut_index = new_index;
            self.restricted_base_rows = false;
            self.last_reduced_costs = None;
            self.basis_epoch.advance();
            self.structure_epoch.advance();
            self.loaded_basis = None;
            self.held_basis = None;
            self.crossed_bound = None;
            self.unrecorded_captures = self.unrecorded_captures.saturating_add(compact_scan);
        } else {
            let cut_refs = self.active_dynamic_cut_refs();
            let cut_ref_count = u64::try_from(cut_refs.len()).unwrap_or(u64::MAX);
            let prior_basis =
                basis::BasisState::capture(&self.simplex, basis::CaptureWeights::Include)
                    .with_cut_refs(cut_refs);
            let capture_cost = capture_entries(&prior_basis).saturating_add(cut_ref_count);

            let mut fresh = Self::from_lowered(Arc::clone(&self.lowered), self.policy);
            fresh
                .simplex
                .activate(active_obj)
                .map_err(|_| SessionError::CutRejected)?;
            fresh.restricted_base_rows = false;
            fresh.last_solve_pivots = self.last_solve_pivots;
            fresh.last_presolve_baseline_scale = self.last_presolve_baseline_scale;
            fresh.last_solve_baseline_scale = self.last_solve_baseline_scale;

            for (idx, entry) in self.dynamic_cuts.iter().enumerate() {
                if is_kept(idx, entry) {
                    let dyn_id =
                        fresh.append_scoped_integer_row(&entry.terms, entry.range, entry.scope)?;
                    if let Some(rref) = entry.row_ref {
                        fresh.set_dynamic_cut_ref(dyn_id, rref);
                    }
                }
            }

            let _ = fresh.load_basis_or_adapt(&prior_basis);
            fresh.unrecorded_captures = self
                .unrecorded_captures
                .saturating_add(self.simplex.pending_copies())
                .saturating_add(capture_cost)
                .saturating_add(compact_scan);
            *self = fresh;
        }

        Ok(())
    }

    /// Number of active dynamic cutting planes appended to this session.
    #[must_use]
    pub fn dynamic_cut_count(&self) -> usize {
        self.dynamic_cuts
            .iter()
            .filter(|entry| entry.active)
            .count()
    }

    /// Returns `(active_rows, active_nnz, scanned_slots)` over dynamic cuts in this session.
    #[must_use]
    pub(crate) fn dynamic_cut_footprint(&self) -> (usize, usize, usize) {
        let mut active_rows = 0_usize;
        let mut active_nnz = 0_usize;
        for entry in &self.dynamic_cuts {
            if entry.active {
                active_rows = active_rows.saturating_add(1);
                active_nnz = active_nnz.saturating_add(entry.terms.len());
            }
        }
        (active_rows, active_nnz, self.dynamic_cuts.len())
    }

    /// Returns active dynamic cut row statuses directly from the current simplex iterate in
    /// `O(|dynamic_cuts|)` without constructing a full [`LpTableau`].
    #[must_use]
    pub(crate) fn dynamic_row_statuses(&self) -> Vec<(basis::DynamicRowId, basis::BasisStatus)> {
        let Some(iter) = self.simplex.iterate() else {
            return Vec::new();
        };

        self.dynamic_cuts
            .iter()
            .filter(|entry| entry.active)
            .filter_map(|entry| {
                iter.row_status(entry.row).map(|st| {
                    (
                        basis::DynamicRowId::from_simplex(entry.row),
                        basis::BasisStatus::from_simplex(st),
                    )
                })
            })
            .collect()
    }

    /// Returns active dynamic cut row metadata `(row_id, terms, range)` from the current session.
    #[must_use]
    pub(crate) fn active_dynamic_cut_rows(&self) -> Vec<ActiveDynamicCutRow<'_>> {
        self.dynamic_cuts
            .iter()
            .filter(|entry| entry.active)
            .map(|entry| ActiveDynamicCutRow {
                row_id: basis::DynamicRowId::from_simplex(entry.row),
                terms: entry.terms.as_slice(),
                range: entry.range,
            })
            .collect()
    }

    /// Reconstructs the exact rational primal vertex of the current simplex basis in canonical
    /// model column order.
    ///
    /// Nonbasic columns rest exactly on the live box side recorded by the basis, and every
    /// nonbasic row (base, cardinality, or active dynamic cut) holds with equality at its live
    /// side. Those tight rows form the square system `B_N x_B = b_N - A_N x_N` over the basic
    /// structural columns, which is solved exactly by p-adic lifting with a sparse Markowitz
    /// fallback bounded by `factor_limit`. The returned point is the exact vertex of the basis;
    /// it is not checked against bounds or constraints here, so callers must verify it before
    /// accepting it as a primal candidate.
    ///
    /// All work is charged to `clock`: one [`clock::CounterFamily::Scan`] unit per column, row,
    /// and tight-row nonzero touched, plus [`clock::CounterFamily::Factorisation`] units for the
    /// exact solve in proportion to the lifting steps or elimination word operations performed.
    pub(crate) fn exact_primal_vertex(
        &self,
        km: &model::Model,
        factor_limit: linear::Limit,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Option<Vec<number::Rational>> {
        if clock::CancelToken::flag_cancelled(cancel) {
            return None;
        }
        let iterate = self.simplex.iterate()?;
        let eng_model = self.simplex.model();
        let num_eng_cols = usize::try_from(eng_model.columns()).ok()?;
        let num_rows = usize::try_from(eng_model.rows()).ok()?;
        let num_cols = km.num_cols();
        if self.lowered.col_map.len() != num_cols || num_eng_cols != num_cols {
            return None;
        }

        let mut nonbasic_values: Vec<Option<i64>> = Vec::with_capacity(num_cols);
        let mut basic_index: Vec<Option<usize>> = vec![None; num_cols];
        let mut basic_count = 0_usize;
        for (km_slot, &sid) in self.lowered.col_map.iter().enumerate() {
            let bounds = self.simplex.bounds(bound::Target::Column(sid))?;
            match iterate.status(sid)? {
                simplex_snapshot::Status::Basic => {
                    *basic_index.get_mut(km_slot)? = Some(basic_count);
                    basic_count = basic_count.saturating_add(1);
                    nonbasic_values.push(None);
                }
                simplex_snapshot::Status::Lower => nonbasic_values.push(Some(bounds.lower())),
                simplex_snapshot::Status::Upper => nonbasic_values.push(Some(bounds.upper())),
            }
        }

        let row_sources = self.row_sources(num_rows);
        let mut system = DirectLinearSystem::with_capacity(basic_count);
        let mut tight_nnz = 0_usize;
        let mut pending_scan = u64::try_from(num_cols.saturating_add(num_rows)).unwrap_or(u64::MAX);
        let mut scratch_terms: Vec<(usize, i64)> = Vec::new();
        for (r_idx, source) in row_sources.iter().enumerate() {
            let r_u32 = u32::try_from(r_idx).ok()?;
            let eng_row = eng_model.row_id(r_u32)?;
            let status = iterate.row_status(eng_row)?;
            if status == simplex_snapshot::Status::Basic {
                continue;
            }
            if self.simplex.row_deactivated(eng_row) || system.row_count() >= basic_count {
                clock.record(clock::CounterFamily::Scan, pending_scan.max(1));
                return None;
            }
            let bounds = self.simplex.bounds(bound::Target::Row(eng_row))?;
            let side_value = if status == simplex_snapshot::Status::Lower {
                bounds.lower()
            } else {
                bounds.upper()
            };
            let mut rhs = RhsAcc::new(i128::from(side_value));
            scratch_terms.clear();
            let mut add_term = |slot: usize, coeff: i64| -> Option<()> {
                if coeff == 0 {
                    return Some(());
                }
                match basic_index.get(slot).copied()? {
                    Some(b_idx) => scratch_terms.push((b_idx, coeff)),
                    None => {
                        let value = nonbasic_values.get(slot).copied().flatten()?;
                        rhs.sub_prod(coeff, value);
                    }
                }
                Some(())
            };
            let row_nnz = match (*source)? {
                RowSource::Linear(slot) => {
                    let terms = km.linear_terms(slot);
                    for t in terms {
                        add_term(t.column.slot(), t.coeff)?;
                    }
                    terms.len()
                }
                RowSource::Card(slot) => {
                    let cols = km.cardinality_columns(slot);
                    for col in cols {
                        add_term(col.slot(), 1)?;
                    }
                    cols.len()
                }
                RowSource::Dynamic(d_idx) => {
                    let cut = self.dynamic_cuts.get(d_idx)?;
                    for &(col, coeff) in &cut.terms {
                        add_term(col.slot(), coeff)?;
                    }
                    cut.terms.len()
                }
            };
            tight_nnz = tight_nnz.saturating_add(row_nnz);
            pending_scan = pending_scan.saturating_add(u64::try_from(row_nnz).unwrap_or(u64::MAX));
            system.push_row(&scratch_terms, rhs.into_bigint());
        }
        clock.record(clock::CounterFamily::Scan, pending_scan.max(1));
        if system.row_count() != basic_count || clock::CancelToken::flag_cancelled(cancel) {
            return None;
        }

        let base_ops = u64::try_from(basic_count.saturating_add(tight_nnz))
            .unwrap_or(u64::MAX)
            .max(1);
        let (numerators, common_den) = if basic_count == 0 {
            (Vec::new(), BigInt::one())
        } else {
            let Some(solved) = system.solve(
                basic_count,
                linear::DixonPolicy::AlwaysFirst,
                factor_limit,
                cancel,
            ) else {
                let failed_ops = match factor_limit {
                    linear::Limit::Steps(cap) => base_ops.min(cap).max(1),
                    linear::Limit::Unlimited | _ => base_ops,
                };
                clock.record(clock::CounterFamily::Factorisation, failed_ops);
                return None;
            };
            let (nums, den) = solved.solution;
            let lift_steps = (den.bits() / 60).max(1);
            clock.record(
                clock::CounterFamily::Factorisation,
                solved
                    .markowitz_ops
                    .max(lift_steps.saturating_mul(base_ops)),
            );
            (nums, den)
        };
        if common_den.is_zero() || numerators.len() != basic_count {
            return None;
        }

        let mut values = Vec::with_capacity(num_cols);
        let mut numer_iter = numerators.into_iter().enumerate();
        for (slot, fixed) in nonbasic_values.iter().enumerate() {
            match fixed {
                Some(v) => values.push(number::Rational::from(i128::from(*v))),
                None => {
                    let b_idx = basic_index.get(slot).copied().flatten()?;
                    let (expected_idx, numer) = numer_iter.next()?;
                    debug_assert_eq!(expected_idx, b_idx);
                    values.push(rational_from_scaled_numerator(numer, &common_den)?);
                }
            }
        }

        Some(values)
    }

    fn row_sources(&self, num_rows: usize) -> Vec<Option<RowSource>> {
        let mut sources: Vec<Option<RowSource>> = vec![None; num_rows];
        for (slot, maybe_rid) in self.lowered.linear_row_map.iter().enumerate() {
            if let Some(rid) = maybe_rid
                && let Ok(r_idx) = usize::try_from(rid.get())
                && let Some(dst) = sources.get_mut(r_idx)
            {
                *dst = Some(RowSource::Linear(slot));
            }
        }
        for (slot, maybe_rid) in self.lowered.card_row_map.iter().enumerate() {
            if let Some(rid) = maybe_rid
                && let Ok(r_idx) = usize::try_from(rid.get())
                && let Some(dst) = sources.get_mut(r_idx)
            {
                *dst = Some(RowSource::Card(slot));
            }
        }
        for (d_idx, entry) in self.dynamic_cuts.iter().enumerate() {
            if entry.active
                && let Ok(r_idx) = usize::try_from(entry.row.get())
                && let Some(dst) = sources.get_mut(r_idx)
            {
                *dst = Some(RowSource::Dynamic(d_idx));
            }
        }

        sources
    }

    /// Computes and certifies an exact rational dual lower bound from the current optimal LP basis
    /// by solving `B^T y_N = c_B` via p-adic lifting with a sparse Markowitz fallback bounded by
    /// `work`.
    pub(crate) fn exact_dual_polish(
        &mut self,
        km: &model::Model,
        work: policy::DetBudget,
        clock: &mut clock::DetClock,
        cancel: Option<&AtomicBool>,
    ) -> Option<number::Rational> {
        if clock::CancelToken::flag_cancelled(cancel)
            || clock.is_frame_expired()
            || !self.simplex.is_optimal()
        {
            return None;
        }
        let polish_start_sub = clock.spent_sub_ticks();

        let iterate = self.simplex.iterate()?;
        let eng_model = self.simplex.model();
        let active_obj = self.simplex.active_objective();
        let num_cols = usize::try_from(eng_model.columns()).ok()?;

        let mut km_slot_to_eng_idx: Vec<Option<u32>> = vec![None; km.num_cols()];
        let mut eng_idx_to_km_slot: Vec<Option<usize>> = vec![None; num_cols];
        for (km_slot, &sid) in self.lowered.col_map.iter().enumerate() {
            let c_u32 = sid.get();
            let c_idx = usize::try_from(c_u32).ok()?;
            if c_idx >= num_cols {
                return None;
            }
            if let Some(dst) = km_slot_to_eng_idx.get_mut(km_slot) {
                *dst = Some(c_u32);
            }
            if let Some(dst) = eng_idx_to_km_slot.get_mut(c_idx) {
                *dst = Some(km_slot);
            }
        }

        let mut costs_min = vec![0_i64; num_cols];
        for (cid, cost) in eng_model.costs(active_obj)? {
            let c_idx = usize::try_from(cid.get()).ok()?;
            let dst = costs_min.get_mut(c_idx)?;
            *dst = cost;
        }

        let mut cols = Vec::with_capacity(num_cols);
        let mut col_statuses = Vec::with_capacity(num_cols);
        let mut col_to_basic = vec![u32::MAX; num_cols];
        let mut basic_cols = Vec::new();
        for c_idx in 0..num_cols {
            let c_u32 = u32::try_from(c_idx).ok()?;
            let eng_col = eng_model.column_id(c_u32)?;
            let km_slot = eng_idx_to_km_slot.get(c_idx).copied().flatten()?;
            let col_spec = km.columns().get(km_slot)?;
            let built_bounds = domain::Bounds::steered(col_spec.lower, col_spec.upper).ok()?;
            let built_steering = eng_model.steering(bound::Target::Column(eng_col))?;
            let bounds = self.simplex.bounds(bound::Target::Column(eng_col))?;
            let status = iterate.status(eng_col)?;
            if status == simplex_snapshot::Status::Basic {
                let b_slot = u32::try_from(basic_cols.len()).ok()?;
                if let Some(dst) = col_to_basic.get_mut(c_idx) {
                    *dst = b_slot;
                }
                basic_cols.push(c_u32);
            }
            cols.push(verify::PolishCol {
                lower: bounds.lower(),
                upper: bounds.upper(),
                free_lower: verify::SideFreedom::from_free(
                    built_steering.lower.is_steering() && bounds.lower() == built_bounds.lower(),
                ),
                free_upper: verify::SideFreedom::from_free(
                    built_steering.upper.is_steering() && bounds.upper() == built_bounds.upper(),
                ),
            });
            col_statuses.push(status);
        }

        let num_rows = usize::try_from(eng_model.rows()).ok()?;
        let row_sources = self.row_sources(num_rows);

        struct OwnedPolishRow {
            terms: Vec<(u32, i64)>,
            box_lower: i64,
            box_upper: i64,
            free_lower: verify::SideFreedom,
            free_upper: verify::SideFreedom,
        }

        let mut owned_rows = Vec::with_capacity(num_rows);
        let mut row_statuses = Vec::with_capacity(num_rows);
        let mut nonbasic_rows = Vec::new();
        let mut total_nnz = 0_usize;

        for r_idx in 0..num_rows {
            let r_u32 = u32::try_from(r_idx).ok()?;
            let eng_row = eng_model.row_id(r_u32)?;
            let status = iterate.row_status(eng_row)?;
            let deactivated = self.simplex.row_deactivated(eng_row);

            let row_entry = if deactivated {
                if status != simplex_snapshot::Status::Basic {
                    return None;
                }
                OwnedPolishRow {
                    terms: Vec::new(),
                    box_lower: 0,
                    box_upper: 0,
                    free_lower: verify::SideFreedom::Free,
                    free_upper: verify::SideFreedom::Free,
                }
            } else {
                let source = row_sources.get(r_idx).copied().flatten()?;
                let mut terms = Vec::new();
                match source {
                    RowSource::Linear(slot) => {
                        for t in km.linear_terms(slot) {
                            if t.coeff == 0 {
                                continue;
                            }
                            let c_u32 =
                                km_slot_to_eng_idx.get(t.column.slot()).copied().flatten()?;
                            terms.push((c_u32, t.coeff));
                        }
                    }
                    RowSource::Card(slot) => {
                        for col in km.cardinality_columns(slot) {
                            let c_u32 = km_slot_to_eng_idx.get(col.slot()).copied().flatten()?;
                            terms.push((c_u32, 1));
                        }
                    }
                    RowSource::Dynamic(d_idx) => {
                        let cut = self.dynamic_cuts.get(d_idx)?;
                        for &(col, coeff) in &cut.terms {
                            if coeff == 0 {
                                continue;
                            }
                            let c_u32 = km_slot_to_eng_idx.get(col.slot()).copied().flatten()?;
                            terms.push((c_u32, coeff));
                        }
                    }
                }
                let bounds = self.simplex.bounds(bound::Target::Row(eng_row))?;
                let st = eng_model.steering(bound::Target::Row(eng_row))?;
                OwnedPolishRow {
                    terms,
                    box_lower: bounds.lower(),
                    box_upper: bounds.upper(),
                    free_lower: verify::SideFreedom::from_free(st.lower.is_steering()),
                    free_upper: verify::SideFreedom::from_free(st.upper.is_steering()),
                }
            };

            total_nnz = total_nnz.saturating_add(row_entry.terms.len());
            owned_rows.push(row_entry);
            row_statuses.push(status);
            if status != simplex_snapshot::Status::Basic {
                nonbasic_rows.push(r_u32);
            }
        }

        let scan_ops = u64::try_from(
            cols.len()
                .saturating_add(owned_rows.len())
                .saturating_add(total_nnz),
        )
        .unwrap_or(u64::MAX)
        .max(1);
        clock.record(clock::CounterFamily::Scan, scan_ops);

        if basic_cols.len() != nonbasic_rows.len() || clock::CancelToken::flag_cancelled(cancel) {
            return None;
        }

        let row_views: Vec<verify::PolishRow<'_>> = owned_rows
            .iter()
            .map(|r| verify::PolishRow {
                terms: &r.terms,
                box_lower: r.box_lower,
                box_upper: r.box_upper,
                free_lower: r.free_lower,
                free_upper: r.free_upper,
            })
            .collect();

        let k = basic_cols.len();
        let has_nonzero_basic_cost = basic_cols.iter().any(|&c_slot| {
            usize::try_from(c_slot)
                .ok()
                .and_then(|idx| costs_min.get(idx).copied())
                .unwrap_or(0)
                != 0
        });
        let (mut y_n_nums, mut y_den, nb_nnz) = if k == 0 || !has_nonzero_basic_cost {
            let nb_nnz: usize = nonbasic_rows
                .iter()
                .filter_map(|&r_slot| {
                    usize::try_from(r_slot)
                        .ok()
                        .and_then(|r_idx| row_views.get(r_idx))
                        .map(|row| row.terms.len())
                })
                .sum();
            (vec![BigInt::zero(); k], BigInt::one(), nb_nnz)
        } else {
            let mut bt_rows: Vec<Vec<(u32, i64)>> = vec![Vec::new(); k];
            let mut bt_nnz = 0_usize;
            let mut nb_nnz = 0_usize;
            for (n_idx_usize, &r_slot) in nonbasic_rows.iter().enumerate() {
                let n_idx = u32::try_from(n_idx_usize).ok()?;
                let r_idx = usize::try_from(r_slot).ok()?;
                let row = row_views.get(r_idx)?;
                nb_nnz = nb_nnz.saturating_add(row.terms.len());
                for &(c_slot, coeff) in row.terms {
                    if coeff == 0 {
                        continue;
                    }
                    let c_idx = usize::try_from(c_slot).ok()?;
                    let &b_slot = col_to_basic.get(c_idx)?;
                    if b_slot == u32::MAX {
                        continue;
                    }
                    let b_idx = usize::try_from(b_slot).ok()?;
                    bt_rows.get_mut(b_idx)?.push((n_idx, coeff));
                    bt_nnz = bt_nnz.saturating_add(1);
                }
            }
            let c_b_rhs: Vec<BigInt> = basic_cols
                .iter()
                .map(|&c_slot| {
                    let cost = usize::try_from(c_slot)
                        .ok()
                        .and_then(|idx| costs_min.get(idx).copied())
                        .unwrap_or(0);
                    BigInt::from(cost)
                })
                .collect();
            let factor_ops = u64::try_from(k.saturating_add(bt_nnz))
                .unwrap_or(u64::MAX)
                .max(1);
            clock.record(clock::CounterFamily::Factorisation, factor_ops);

            let (mut nums, mut den) = match dixon::solve_i64_scaled(k, &bt_rows, &c_b_rhs) {
                Some((nums, den)) => {
                    let lift_steps = (den.bits() / 60).max(1);
                    let dixon_ops = lift_steps.saturating_mul(factor_ops);
                    clock.record(clock::CounterFamily::CorrectionWide, dixon_ops);
                    (nums, den)
                }
                None => {
                    clock.record(clock::CounterFamily::CorrectionWide, factor_ops);
                    if clock::CancelToken::flag_cancelled(cancel) || clock.is_frame_expired() {
                        return None;
                    }
                    let polish_spent = clock.spent_sub_ticks().saturating_sub(polish_start_sub);
                    let cw_rate =
                        u64::from(clock.weights().rate(clock::CounterFamily::CorrectionWide))
                            .max(1);
                    let rem_sub = work.sub_ticks().saturating_sub(polish_spent);
                    let step_cap = (rem_sub / cw_rate).max(1);
                    let res = linear::solve_i64_scaled(
                        k,
                        &bt_rows,
                        &c_b_rhs,
                        linear::Limit::Steps(step_cap),
                        cancel,
                    )?;
                    clock.record(
                        clock::CounterFamily::CorrectionWide,
                        res.markowitz_ops.max(1),
                    );
                    res.solution
                }
            };
            verify::normalize_positive_den(&mut nums, &mut den);
            (nums, den, nb_nnz)
        };

        verify::normalize_positive_den(&mut y_n_nums, &mut y_den);
        let verify_ops = u64::try_from(
            cols.len()
                .saturating_add(basic_cols.len())
                .saturating_add(nb_nnz),
        )
        .unwrap_or(u64::MAX)
        .max(1);
        clock.record(clock::CounterFamily::CorrectionWide, verify_ops);

        let eval_ctx = verify::PolishEvalContext {
            cols: &cols,
            rows: &row_views,
            costs_min: &costs_min,
            offset_min: 0,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
            nonbasic_rows: &nonbasic_rows,
        };

        verify::verify_duals_and_bound(&eval_ctx, &y_n_nums, &y_den)
    }

    fn build_farkas_ray(&mut self, farkas: &cert::Farkas) -> Option<FarkasRay> {
        if self.restricted_base_rows {
            return None;
        }
        let mults = farkas.multipliers();
        if mults.is_empty() {
            return None;
        }
        if self.base_row_origins.is_none() {
            let base_count = usize::try_from(self.lowered.simplex_model.rows()).unwrap_or(0);
            let mut origins = vec![None; base_count];
            for (slot, maybe_rid) in self.lowered.linear_row_map.iter().enumerate() {
                if let Some(rid) = maybe_rid
                    && let Ok(idx) = usize::try_from(rid.get())
                    && let Some(dst) = origins.get_mut(idx)
                {
                    *dst = Some(BaseRowOrigin::Linear(slot));
                }
            }
            for (slot, maybe_rid) in self.lowered.card_row_map.iter().enumerate() {
                if let Some(rid) = maybe_rid
                    && let Ok(idx) = usize::try_from(rid.get())
                    && let Some(dst) = origins.get_mut(idx)
                {
                    *dst = Some(BaseRowOrigin::Card(slot));
                }
            }
            self.base_row_origins = Some(origins);
        }
        let origins = self.base_row_origins.as_ref()?;
        let mut entries = Vec::with_capacity(mults.len());
        for &(rid, mult) in mults {
            if mult.numerator() == 0 {
                continue;
            }
            let multiplier = DyadicMultiplier::from_simplex(mult)?;
            let origin = if let Ok(idx) = usize::try_from(rid.get())
                && let Some(Some(base)) = origins.get(idx)
            {
                match *base {
                    BaseRowOrigin::Linear(slot) => FarkasRowOrigin::LinearRow(slot),
                    BaseRowOrigin::Card(slot) => FarkasRowOrigin::CardinalityRow(slot),
                }
            } else {
                let &d_idx = self.dynamic_cut_index.get(&rid)?;
                let cut = self.dynamic_cuts.get(d_idx).filter(|entry| entry.active)?;
                match cut.scope {
                    DynamicCutScope::Global => FarkasRowOrigin::GlobalCut {
                        terms: cut.terms.clone(),
                        range: cut.range,
                    },
                    DynamicCutScope::NodeLocal => FarkasRowOrigin::NodeLocal {
                        terms: cut.terms.clone(),
                        range: cut.range,
                    },
                }
            };
            entries.push(FarkasRayEntry { origin, multiplier });
        }

        (!entries.is_empty()).then_some(FarkasRay { entries })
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
fn capture_entries(captured: &basis::BasisState) -> u64 {
    let (statuses, weights) = captured.snapshot.footprint();
    u64::from(statuses).saturating_add(u64::from(weights))
}

/// Fast `i128`-first RHS accumulator that promotes to `BigInt` only on overflow.
pub(crate) enum RhsAcc {
    Narrow(i128),
    Wide(BigInt),
}

impl RhsAcc {
    pub(crate) fn new(initial: i128) -> Self {
        Self::Narrow(initial)
    }

    pub(crate) fn sub_prod(&mut self, coeff: i64, val: i64) {
        let prod = i128::from(coeff) * i128::from(val);
        match self {
            Self::Narrow(acc) => {
                if let Some(next) = acc.checked_sub(prod) {
                    *acc = next;
                } else {
                    *self = Self::Wide(BigInt::from(*acc) - BigInt::from(prod));
                }
            }
            Self::Wide(acc) => *acc -= BigInt::from(prod),
        }
    }

    pub(crate) fn into_bigint(self) -> BigInt {
        match self {
            Self::Narrow(acc) => BigInt::from(acc),
            Self::Wide(acc) => acc,
        }
    }
}

/// Sparse linear system builder preferring direct `i64` rows and promoting lazily to `BigInt`
/// only when duplicate column entries overflow `i64` or indices exceed `u32::MAX`.
pub(crate) struct DirectLinearSystem {
    i64_rows: Vec<Vec<(u32, i64)>>,
    wide_rows: Option<Vec<Vec<(usize, BigInt)>>>,
    rhs: Vec<BigInt>,
    nnz: usize,
}

impl DirectLinearSystem {
    pub(crate) fn with_capacity(rows: usize) -> Self {
        Self {
            i64_rows: Vec::with_capacity(rows),
            wide_rows: None,
            rhs: Vec::with_capacity(rows),
            nnz: 0,
        }
    }

    pub(crate) fn row_count(&self) -> usize {
        self.rhs.len()
    }

    pub(crate) fn nnz(&self) -> usize {
        self.nnz
    }

    pub(crate) fn push_row(&mut self, raw_terms: &[(usize, i64)], rhs_val: BigInt) {
        self.rhs.push(rhs_val);
        if let Some(wide) = &mut self.wide_rows {
            let row = coalesce_wide_terms(raw_terms);
            self.nnz = self.nnz.saturating_add(row.len());
            wide.push(row);
            return;
        }
        if let Some(row) = build_coalesced_i64_row(raw_terms) {
            self.nnz = self.nnz.saturating_add(row.len());
            self.i64_rows.push(row);
        } else {
            let mut wide: Vec<Vec<(usize, BigInt)>> = std::mem::take(&mut self.i64_rows)
                .into_iter()
                .map(|r| {
                    r.into_iter()
                        .map(|(col, val)| (usize::try_from(col).unwrap_or(0), BigInt::from(val)))
                        .collect()
                })
                .collect();
            let row = coalesce_wide_terms(raw_terms);
            self.nnz = self.nnz.saturating_add(row.len());
            wide.push(row);
            self.wide_rows = Some(wide);
        }
    }

    pub(crate) fn solve(
        &self,
        unknowns: usize,
        dixon: linear::DixonPolicy,
        limit: linear::Limit,
        cancel: Option<&AtomicBool>,
    ) -> Option<linear::SolveResult<dixon::ScaledSolution>> {
        match &self.wide_rows {
            Some(wide) => {
                linear::solve_bigint_scaled_with(unknowns, wide, &self.rhs, dixon, limit, cancel)
            }
            None => linear::solve_i64_scaled_with(
                unknowns,
                &self.i64_rows,
                &self.rhs,
                dixon,
                limit,
                cancel,
            ),
        }
    }

    pub(crate) fn into_rational_equations(
        self,
    ) -> Vec<(BTreeMap<usize, BigRational>, BigRational)> {
        match self.wide_rows {
            Some(wide) => wide
                .into_iter()
                .zip(self.rhs)
                .map(|(row, b)| {
                    let map = row
                        .into_iter()
                        .map(|(c, v)| (c, BigRational::from_integer(v)))
                        .collect();
                    (map, BigRational::from_integer(b))
                })
                .collect(),
            None => self
                .i64_rows
                .into_iter()
                .zip(self.rhs)
                .map(|(row, b)| {
                    let map = row
                        .into_iter()
                        .filter_map(|(c, v)| {
                            Some((
                                usize::try_from(c).ok()?,
                                BigRational::from_integer(BigInt::from(v)),
                            ))
                        })
                        .collect();
                    (map, BigRational::from_integer(b))
                })
                .collect(),
        }
    }
}

pub(crate) fn rational_from_scaled_numerator(
    numer: BigInt,
    common_den: &BigInt,
) -> Option<number::Rational> {
    if common_den.is_one()
        && let Ok(val) = i128::try_from(&numer)
    {
        return Some(number::Rational::from(val));
    }
    number::Rational::from_bigint_parts(numer, common_den.clone()).ok()
}

fn build_coalesced_i64_row(raw_terms: &[(usize, i64)]) -> Option<Vec<(u32, i64)>> {
    let mut row = Vec::with_capacity(raw_terms.len());
    for &(col, coeff) in raw_terms {
        if coeff == 0 {
            continue;
        }
        row.push((u32::try_from(col).ok()?, coeff));
    }
    let strictly_increasing = row
        .windows(2)
        .all(|w| matches!((w.first(), w.get(1)), (Some(&(a, _)), Some(&(b, _))) if a < b));
    if strictly_increasing {
        return Some(row);
    }
    row.sort_unstable_by_key(|&(col, _)| col);
    let mut write = 0_usize;
    let mut read = 0_usize;
    while read < row.len() {
        let Some(&(col, first)) = row.get(read) else {
            break;
        };
        let mut sum = i128::from(first);
        read += 1;
        while let Some(&(next_col, next_val)) = row.get(read)
            && next_col == col
        {
            sum = sum.checked_add(i128::from(next_val))?;
            read += 1;
        }
        if sum != 0 {
            let coeff = i64::try_from(sum).ok()?;
            if let Some(dst) = row.get_mut(write) {
                *dst = (col, coeff);
            }
            write += 1;
        }
    }
    row.truncate(write);
    Some(row)
}

fn coalesce_wide_terms(raw_terms: &[(usize, i64)]) -> Vec<(usize, BigInt)> {
    let mut pairs: Vec<(usize, i64)> = raw_terms
        .iter()
        .copied()
        .filter(|&(_, coeff)| coeff != 0)
        .collect();
    pairs.sort_unstable_by_key(|&(col, _)| col);
    let mut out: Vec<(usize, BigInt)> = Vec::with_capacity(pairs.len());
    let mut read = 0_usize;
    while read < pairs.len() {
        let Some(&(col, first)) = pairs.get(read) else {
            break;
        };
        let mut sum = BigInt::from(first);
        read += 1;
        while let Some(&(next_col, next_val)) = pairs.get(read)
            && next_col == col
        {
            sum += BigInt::from(next_val);
            read += 1;
        }
        if !sum.is_zero() {
            out.push((col, sum));
        }
    }
    out
}

/// Origin of a tableau row mapped back to canonical MIP problem or dynamic rows.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LpTableauRowOrigin {
    /// Original model constraint (`Linear` or `Cardinality`).
    Problem(problem::constraint::Id),
    /// Appended dynamic cutting-plane row in this [`LpSession`].
    Dynamic(basis::DynamicRowId),
}

/// Basic variable identity read from an optimal basis header.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LpTableauBasic {
    /// Structural MIP column.
    Column(problem::column::Id),
    /// Original model constraint logical slack/surplus variable.
    ProblemRow(problem::constraint::Id),
}

/// Opaque basis position handle bound to one [`LpTableau`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LpTableauPosition<'e>(solve::tableau::Position<'e>);

impl LpTableauPosition<'_> {
    /// Returns the deterministic basis row slot index.
    #[must_use]
    pub fn slot(&self) -> u32 {
        self.0.get()
    }
}

/// Scoped bridge view of an active simplex basis tableau hiding `milp_simplex` types.
pub struct LpTableau<'e> {
    tab: solve::tableau::Tableau<'e>,
    s_col_to_mip: Vec<Option<problem::column::Id>>,
    s_row_to_origin: Vec<Option<(simplex_model::row::Id, LpTableauRowOrigin)>>,
    col_statuses: Vec<Option<basis::BasisStatus>>,
    constraint_row_statuses: Vec<Option<basis::BasisStatus>>,
    dynamic_row_statuses: Vec<(basis::DynamicRowId, basis::BasisStatus)>,
}

impl<'e> LpTableau<'e> {
    /// Returns cached basis statuses indexed by canonical MIP column slot.
    #[must_use]
    pub fn col_statuses(&self) -> &[Option<basis::BasisStatus>] {
        &self.col_statuses
    }

    /// Returns cached basis statuses indexed by canonical constraint identifier slot.
    #[must_use]
    pub fn constraint_row_statuses(&self) -> &[Option<basis::BasisStatus>] {
        &self.constraint_row_statuses
    }

    /// Returns cached dynamic cut row statuses paired with their [`basis::DynamicRowId`].
    #[must_use]
    pub fn dynamic_row_statuses(&self) -> &[(basis::DynamicRowId, basis::BasisStatus)] {
        &self.dynamic_row_statuses
    }

    /// Returns basis header entries mapped back to canonical columns and problem rows.
    #[must_use]
    pub fn header(&self) -> Vec<(LpTableauPosition<'e>, Option<LpTableauBasic>)> {
        self.tab
            .header()
            .into_iter()
            .map(|(pos, basic)| {
                let mapped = match basic {
                    solve::tableau::Basic::Column(sc) => self
                        .s_col_to_mip
                        .get(usize::try_from(sc.get()).unwrap_or(usize::MAX))
                        .copied()
                        .flatten()
                        .map(LpTableauBasic::Column),
                    solve::tableau::Basic::Logical(sr) => self
                        .s_row_to_origin
                        .get(usize::try_from(sr.get()).unwrap_or(usize::MAX))
                        .copied()
                        .flatten()
                        .and_then(|(_, orig)| match orig {
                            LpTableauRowOrigin::Problem(cid) => {
                                Some(LpTableauBasic::ProblemRow(cid))
                            }
                            LpTableauRowOrigin::Dynamic(_) => None,
                        }),
                };
                (LpTableauPosition(pos), mapped)
            })
            .collect()
    }

    /// Returns the dual steepest-edge weight of `pos`, when available.
    #[must_use]
    pub fn edge_weight(&self, pos: &LpTableauPosition<'e>) -> Option<f64> {
        self.tab.edge_weight(&pos.0)
    }

    /// Computes one `B^{-1}` row for `pos`, returning mapped `(origin, rho)` nonzeros.
    pub fn inverse_row(
        &mut self,
        pos: &LpTableauPosition<'e>,
    ) -> Option<Vec<(LpTableauRowOrigin, f64)>> {
        let mut raw = Vec::new();
        self.tab.inverse_row(&pos.0, &mut raw).ok()?;
        let out = raw
            .into_iter()
            .filter_map(|(sr, rho)| {
                self.s_row_to_origin
                    .get(usize::try_from(sr.get()).unwrap_or(usize::MAX))
                    .copied()
                    .flatten()
                    .map(|(_, orig)| (orig, rho))
            })
            .collect();

        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::row_origin;
    use milp_exact::number;

    use crate::kernel::model;
    use crate::lp_bridge::{basis, session};
    use crate::policy;

    #[test]
    fn incremental_session_tightens_appends_cut_and_undoes_domain_cleanly() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = session::LpRequest::from_policy(&lp_pol);

        let base = lp.solve(req, None, &mut clk).unwrap();
        match base {
            session::LpOutcome::Optimal { safe_bound, .. } => {
                // min x0 + 3 x1 s.t. x0 + x1 >= 2 -> x0=2, x1=0, obj=2.
                assert_eq!(safe_bound.unwrap().value().floor(), Some(2));
            }
            other => panic!("expected base Optimal, got {other:?}"),
        }

        let mark = lp.mark();
        let _ = lp.tighten_column(x0, domain::Side::Upper, 1).unwrap();
        let q = |n: i64, d: i64| BigRational::new(BigInt::from(n), BigInt::from(d));
        // Cut: 1/2 x0 + 1/2 x1 >= 3/2  ==>  x0 + x1 >= 3
        let _ = lp
            .append_scaled_cut(&[(x0, q(1, 2)), (x1, q(1, 2))], Some(&q(3, 2)), None)
            .unwrap();
        assert_eq!(lp.dynamic_cut_count(), 1);

        let cut_out = lp.solve(req, None, &mut clk).unwrap();
        match cut_out {
            session::LpOutcome::Optimal { safe_bound, .. } => {
                // With x0 <= 1 and x0 + x1 >= 3 -> x0=1, x1=2 -> obj = 1 + 6 = 7!
                assert_eq!(safe_bound.unwrap().value().floor(), Some(7));
            }
            other => panic!("expected tighten+cut Optimal, got {other:?}"),
        }

        lp.undo(mark).unwrap();
        let restored = lp.solve(req, None, &mut clk).unwrap();
        match restored {
            session::LpOutcome::Optimal { safe_bound, .. } => {
                // Cut remains in rowset (x0 + x1 >= 3), while x0 <= 1 is undone -> x0=3, x1=0, obj=3.
                assert_eq!(safe_bound.unwrap().value().floor(), Some(3));
            }
            other => panic!("expected restored Optimal, got {other:?}"),
        }
    }

    /// Re-seating along every polish pass keeps the active objective level, and a warm pass
    /// restarts from the optimal basis it was handed.
    #[test]
    fn reseat_keeps_the_active_level_and_warm_basis_across_the_polish_ladder() {
        let mut mb = builder::Builder::new();
        let cont = || column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap();
        let x0 = mb.add_column(cont()).unwrap();
        let x1 = mb.add_column(cont()).unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 2)],
            domain::Range::AtLeast(6),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        for terms in [vec![(x0, 1), (x1, 3)], vec![(x0, 2), (x1, 1)]] {
            mb.add_level(
                objective::Sense::Minimize,
                terms,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        }
        let prob = mb.build().unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let req =
            session::LpRequest::from_policy(&lp_pol).with_bound_mode(policy::BoundEvalMode::Direct);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let bound_of = |out: session::LpOutcome| match out {
            session::LpOutcome::Optimal { safe_bound, .. } => safe_bound.map(|b| b.value()),
            other => panic!("expected Optimal, got {other:?}"),
        };

        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        lp.activate_objective(1).unwrap();
        // Level 1: min 2 x0 + x1 s.t. x0 + 2 x1 >= 6 -> x1 = 3 (level 0 would give 6).
        let expected = bound_of(lp.solve(req, None, &mut clk).unwrap());
        assert_eq!(expected.and_then(|b| b.floor()), Some(3));
        for pass in milp_simplex::policy::Polish::LADDER {
            assert!(lp.reseat(pass, None).unwrap());
            let pivots = lp.counters().pivots;
            assert_eq!(bound_of(lp.solve(req, None, &mut clk).unwrap()), expected);
            if pass.start() == milp_simplex::policy::PolishStart::Warm {
                assert_eq!(lp.counters().pivots, pivots, "{pass:?}");
            }
        }
    }

    #[test]
    fn deactivate_dynamic_cuts_since_unwinds_branch_local_rows_and_compacts() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 4)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = session::LpRequest::from_policy(&lp_pol);

        // Repeat dynamic append + unwind past compaction threshold (`max(rows/4, 16) = 16`)
        // to ensure both deactivation and compaction restore baseline bound = 2 cleanly.
        for _ in 0..20 {
            let box_mark = lp.mark();
            let dyn_mark = lp.dynamic_cut_mark();
            let _ = lp
                .append_integer_row(&[(x0, 1), (x1, 1)], domain::Range::AtLeast(4))
                .unwrap();
            assert_eq!(lp.dynamic_cut_count(), 1);
            let cut_res = lp.solve(req, None, &mut clk).unwrap();
            match cut_res {
                session::LpOutcome::Optimal { safe_bound, .. } => {
                    assert_eq!(safe_bound.unwrap().value().floor(), Some(4));
                }
                other => panic!("expected cut Optimal, got {other:?}"),
            }

            lp.undo(box_mark).unwrap();
            lp.deactivate_dynamic_cuts_since(dyn_mark).unwrap();
            assert_eq!(lp.dynamic_cut_count(), 0);

            let restored = lp.solve(req, None, &mut clk).unwrap();
            match restored {
                session::LpOutcome::Optimal { safe_bound, .. } => {
                    assert_eq!(safe_bound.unwrap().value().floor(), Some(2));
                }
                other => panic!("expected restored Optimal, got {other:?}"),
            }
        }
    }

    #[test]
    fn load_basis_or_adapt_transfers_across_divergent_cut_sets() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp1 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut lp2 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = session::LpRequest::from_policy(&lp_pol);

        let _ = lp1
            .append_global_integer_row(&[(x0, 1), (x1, 1)], domain::Range::AtLeast(3))
            .unwrap();
        assert!(matches!(
            lp1.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        let cut_basis = lp1.capture_basis(basis::CaptureWeights::Include);

        // Restoring cut-carrying basis onto base model without cuts (fewer rows) adapts cleanly.
        assert!(lp2.load_basis(&cut_basis).is_err());
        lp2.load_basis_or_adapt(&cut_basis).unwrap();
        assert!(matches!(
            lp2.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        let base_basis = lp2.capture_basis(basis::CaptureWeights::Include);

        // Restoring base basis onto cut-augmented session adapts cleanly as well.
        lp1.load_basis_or_adapt(&base_basis).unwrap();
        assert!(matches!(
            lp1.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
    }

    #[test]
    fn compaction_preserves_surviving_active_cuts_and_warm_basis() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x2 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 3), (x2, 5)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = session::LpRequest::from_policy(&lp_pol);

        // Append a surviving global cut (`x1 + x2 >= 2`) so optimal basis must keep x0=1, x1=2, x2=0.
        let _ = lp
            .append_global_integer_row(&[(x1, 1), (x2, 1)], domain::Range::AtLeast(2))
            .unwrap();
        match lp.solve(req, None, &mut clk).unwrap() {
            session::LpOutcome::Optimal { safe_bound, .. } => {
                // min x0 + 3 x1 + 5 x2 s.t. x0+x1+x2 >= 3, x1+x2 >= 2 -> x0=1, x1=2 -> obj=7.
                assert_eq!(safe_bound.unwrap().value().floor(), Some(7));
            }
            other => panic!("expected global-cut Optimal, got {other:?}"),
        }

        // Accumulate 16 inactive node-local cuts so compaction triggers right on the last iteration.
        for _ in 0..16 {
            let dyn_mark = lp.dynamic_cut_mark();
            let _ = lp
                .append_integer_row(&[(x0, 1), (x1, 1)], domain::Range::AtLeast(1))
                .unwrap();
            lp.deactivate_dynamic_cuts_since(dyn_mark).unwrap();
        }
        assert_eq!(lp.dynamic_cut_count(), 1);
        assert_eq!(lp.dynamic_cut_mark(), 1);

        // Resolving immediately after compaction must preserve the global cut and take 0 pivots
        // via the warm basis, and the surviving global cut remains visible in the tableau.
        let pivots_before = lp.counters().pivots;
        match lp.solve(req, None, &mut clk).unwrap() {
            session::LpOutcome::Optimal { safe_bound, .. } => {
                assert_eq!(safe_bound.unwrap().value().floor(), Some(7));
            }
            other => panic!("expected compacted Optimal, got {other:?}"),
        }
        assert_eq!(lp.counters().pivots, pivots_before);

        let tab = lp.tableau(&prob).expect("tableau");
        assert_eq!(tab.dynamic_row_statuses().len(), 1);
    }

    #[test]
    fn loaded_basis_elides_redundant_loads_across_undo_resume_and_records_farkas_ray() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = session::LpRequest::from_policy(&lp_pol);

        assert!(matches!(
            lp.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        let captured = lp.capture_basis(basis::CaptureWeights::Include);
        let mark = lp.mark();
        let dyn_mark = lp.dynamic_cut_mark();
        let hold = lp.hold();

        // Short-circuits immediately when `loaded_basis` matches via `Arc::ptr_eq`, and survives
        // `undo`, no-op `deactivate_dynamic_cuts_since`, and `resume`.
        let factors_before = lp.counters().touched.linear.factor;
        lp.load_basis_or_adapt(&captured).unwrap();
        lp.undo(mark).unwrap();
        lp.deactivate_dynamic_cuts_since(dyn_mark).unwrap();
        lp.load_basis_or_adapt(&captured).unwrap();
        assert_eq!(lp.counters().touched.linear.factor, factors_before);

        // Proving infeasibility populates `last_farkas_ray`; `resume` clears it and restores `loaded_basis`.
        let _ = lp.tighten_column(x0, domain::Side::Upper, 0).unwrap();
        let out = lp.solve(req, None, &mut clk).unwrap();
        assert!(matches!(
            out,
            session::LpOutcome::Infeasible { verified: true, .. }
        ));
        assert!(lp.last_farkas_ray().is_some());

        lp.undo(mark).unwrap();
        assert!(lp.last_farkas_ray().is_none());
        lp.resume(&hold).unwrap();
        let factors_after_resume = lp.counters().touched.linear.factor;
        lp.load_basis_or_adapt(&captured).unwrap();
        assert_eq!(lp.counters().touched.linear.factor, factors_after_resume);
    }

    #[test]
    fn exact_dual_polish_recovers_exact_bound_from_non_dyadic_dual_basis() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 4), (x1, 3)],
            domain::Range::AtMost(7),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x0, 3), (x1, 4)],
            domain::Range::AtMost(7),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        let obj_id = mb.objective(vec![(x0, -150), (x1, -159)]).unwrap();
        mb.level(objective::Level::new(
            obj_id,
            0_i128,
            None,
            objective::HoldRule::exact(),
            None,
            objective::Position::Last,
        ))
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_kernel_model(&km, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = session::LpRequest::from_policy(&lp_pol);

        match lp.solve(req, None, &mut clk).unwrap() {
            session::LpOutcome::Optimal { safe_bound, .. } => {
                let sb_rat = number::Rational::from_value(safe_bound.unwrap().value());
                assert!(sb_rat <= number::Rational::from(-309_i128));
            }
            other => panic!("expected Optimal LP, got {other:?}"),
        }

        let polished = lp
            .exact_dual_polish(&km, lp.policy().node_work_cap, &mut clk, None)
            .unwrap();
        assert_eq!(polished, number::Rational::from(-309_i128));
    }

    #[test]
    fn refactor_trigger_respects_policy_across_row_counts() {
        let build_lp = |rows: usize, refactor: policy::RefactorMode| {
            let mut mb = builder::Builder::new();
            let x0 = mb
                .add_column(
                    column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                )
                .unwrap();
            for r in 0..rows {
                mb.add_linear_domain(
                    vec![(x0, 1)],
                    domain::Range::AtLeast(1),
                    constraint::Origin::Model(constraint::Tag::new(u32::try_from(r).unwrap())),
                )
                .unwrap();
            }
            mb.add_level(
                objective::Sense::Minimize,
                vec![(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let lp_pol = policy::LpBridgePolicy {
                refactor,
                ..policy::LpBridgePolicy::default()
            };
            session::LpSession::from_problem(&prob, lp_pol).unwrap()
        };

        for rows in [100, 4_000, 4_001] {
            let amort = build_lp(rows, policy::RefactorMode::Amortised);
            assert_eq!(
                amort.simplex.policy().refactor.trigger,
                milp_simplex::policy::RefactorTrigger::Amortised
            );
            let fixed = build_lp(rows, policy::RefactorMode::UpdateLimit);
            assert_eq!(
                fixed.simplex.policy().refactor.trigger,
                milp_simplex::policy::RefactorTrigger::UpdateLimit
            );
        }
    }

    #[test]
    fn fast_paths_skip_primal_capture_and_read_dynamic_row_statuses() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let cut_id = lp
            .append_integer_row(&[(x0, 1), (x1, 1)], domain::Range::AtLeast(3))
            .unwrap();

        let req = session::LpRequest::from_policy(&lp_pol).with_capture_primal(policy::Switch::Off);
        match lp.solve(req, None, &mut clk).unwrap() {
            session::LpOutcome::Optimal { primal, .. } => {
                assert!(primal.is_empty());
            }
            other => panic!("expected Optimal, got {other:?}"),
        }

        let dyn_statuses = lp.dynamic_row_statuses();
        let tab_statuses = lp
            .tableau(&prob)
            .expect("tableau")
            .dynamic_row_statuses()
            .to_vec();
        assert_eq!(dyn_statuses.len(), 1);
        assert_eq!(dyn_statuses.first().map(|&(id, _)| id), Some(cut_id));
        assert_eq!(dyn_statuses, tab_statuses);
    }

    #[test]
    fn append_integer_rows_batches_cuts_and_filters_rejected_rows() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = session::LpRequest::from_policy(&lp_pol);

        assert!(matches!(
            lp.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        assert!(lp.append_integer_rows(&[]).unwrap().is_empty());

        let cut_refactors_before = lp.counters().rebuilds.routine.cut;
        let ids = lp
            .append_integer_rows(&[
                (&[(x0, 1), (x1, 1)], domain::Range::AtLeast(4)),
                (&[(x0, 1), (x1, 1)], domain::Range::AtLeast(25)),
                (&[(x0, 1), (x1, 2)], domain::Range::AtLeast(6)),
            ])
            .unwrap();
        assert_eq!(ids.len(), 3);
        assert!(ids.first().copied().flatten().is_some());
        assert!(ids.get(1).copied().flatten().is_none());
        assert!(ids.get(2).copied().flatten().is_some());
        assert_eq!(lp.dynamic_cut_count(), 2);

        match lp.solve(req, None, &mut clk).unwrap() {
            session::LpOutcome::Optimal { safe_bound, .. } => {
                assert_eq!(safe_bound.unwrap().value().floor(), Some(6));
            }
            other => panic!("expected batch-cut Optimal, got {other:?}"),
        }
        assert_eq!(lp.counters().rebuilds.routine.cut, cut_refactors_before + 1);

        let unknown_col = column::Id::new(99);
        assert!(matches!(
            lp.append_integer_rows(&[(&[(unknown_col, 1)], domain::Range::AtLeast(1))]),
            Err(session::SessionError::UnknownColumn { slot: 99 })
        ));
        assert_eq!(lp.dynamic_cut_count(), 2);
    }

    #[test]
    fn deactivate_dynamic_cuts_removes_interior_rows_and_tracks_refs() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = session::LpRequest::from_policy(&lp_pol);

        let ids = lp
            .append_integer_rows(&[
                (&[(x0, 1), (x1, 1)], domain::Range::AtLeast(3)),
                (&[(x0, 1), (x1, 1)], domain::Range::AtLeast(5)),
                (&[(x0, 1)], domain::Range::AtLeast(4)),
            ])
            .unwrap();
        let id0 = ids.first().copied().flatten().unwrap();
        let id1 = ids.get(1).copied().flatten().unwrap();
        let id2 = ids.get(2).copied().flatten().unwrap();

        let r0 = row_origin::RowRef::Pool(row_origin::PoolRef::new(0));
        let r1 = row_origin::RowRef::Pool(row_origin::PoolRef::new(1));
        let r2 = row_origin::RowRef::Pool(row_origin::PoolRef::new(2));
        lp.set_dynamic_cut_ref(id0, r0);
        lp.set_dynamic_cut_ref(id1, r1);
        lp.set_dynamic_cut_ref(id2, r2);
        assert_eq!(
            lp.active_dynamic_cut_refs(),
            vec![Some(r0), Some(r1), Some(r2)]
        );

        match lp.solve(req, None, &mut clk).unwrap() {
            session::LpOutcome::Optimal { safe_bound, .. } => {
                assert_eq!(safe_bound.unwrap().value().floor(), Some(5));
            }
            other => panic!("expected all-cuts Optimal, got {other:?}"),
        }

        // Deactivate only the interior cut (`id1`) while retaining `id0` and `id2`.
        lp.deactivate_dynamic_cuts(&[id1]).unwrap();
        assert_eq!(lp.dynamic_cut_count(), 2);
        assert_eq!(lp.active_dynamic_cut_refs(), vec![Some(r0), None, Some(r2)]);

        match lp.solve(req, None, &mut clk).unwrap() {
            session::LpOutcome::Optimal { safe_bound, .. } => {
                assert_eq!(safe_bound.unwrap().value().floor(), Some(4));
            }
            other => panic!("expected interior-deactivated Optimal, got {other:?}"),
        }
    }

    #[test]
    fn row_duals_extracts_linear_row_multipliers_in_model_order() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        // Row 0: x0 + x1 >= 3 (binding at optimum -> dual = 2)
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        // Row 1: x0 <= 10 (slack at optimum -> dual = 0)
        mb.add_linear_domain(
            vec![(x0, 1)],
            domain::Range::AtMost(10),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        // min 2 x0 + 5 x1 -> x0 = 3, x1 = 0, y0 = 2, y1 = 0.
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 2), (x1, 5)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = session::LpRequest::from_policy(&lp_pol);
        let outcome = lp.solve(req, None, &mut clk).unwrap();
        assert!(matches!(outcome, session::LpOutcome::Optimal { .. }));

        let duals = lp
            .row_duals(&prob)
            .expect("duals available after optimal solve");
        assert_eq!(duals.len(), 2);
        let d0 = duals.first().copied().unwrap_or(0.0);
        let d1 = duals.get(1).copied().unwrap_or(0.0);
        assert!((d0.abs() - 2.0).abs() < 1e-6, "unexpected row 0 dual: {d0}");
        assert!(d1.abs() < 1e-6, "unexpected row 1 dual: {d1}");
    }

    #[test]
    fn presolve_warm_start_uncrushes_and_certifies_exact_safe_bound_across_ladder() {
        for blocks in [1_usize, 2, 4] {
            let mut mb = builder::Builder::new();
            let mut obj_terms = Vec::new();
            let mut cross_terms = Vec::new();

            for b_idx in 0..blocks {
                let x = mb
                    .add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap();
                let y = mb
                    .add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap();
                let p1 = mb
                    .add_column(
                        column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap();
                let p2 = mb
                    .add_column(
                        column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap();
                let s_dual = mb
                    .add_column(
                        column::Column::bounded(0, 100, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap();

                // Singleton row: 2*x <= 12
                mb.add_linear_domain(
                    vec![(x, 2)],
                    domain::Range::AtMost(12),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .unwrap();
                // Parallel pair + dual singleton + core rows.
                mb.add_linear_domain(
                    vec![(x, 1), (p1, 1), (p2, 1)],
                    domain::Range::AtLeast(5),
                    constraint::Origin::Model(constraint::Tag::new(1)),
                )
                .unwrap();
                mb.add_linear_domain(
                    vec![(y, 1), (p1, 2), (p2, 2)],
                    domain::Range::AtLeast(6),
                    constraint::Origin::Model(constraint::Tag::new(2)),
                )
                .unwrap();
                mb.add_linear_domain(
                    vec![(s_dual, 1), (y, 1)],
                    domain::Range::AtLeast(8),
                    constraint::Origin::Model(constraint::Tag::new(3)),
                )
                .unwrap();

                let w = i64::try_from(b_idx + 1).unwrap();
                obj_terms.extend([(x, 3 + w), (y, 5), (p1, 2), (p2, 2), (s_dual, 4)]);
                cross_terms.push((x, 1));
                cross_terms.push((y, 1));
            }
            if blocks > 1 {
                mb.add_linear_domain(
                    cross_terms,
                    domain::Range::AtLeast(i64::try_from(blocks * 3).unwrap()),
                    constraint::Origin::Model(constraint::Tag::new(99)),
                )
                .unwrap();
            }
            mb.add_level(
                objective::Sense::Minimize,
                obj_terms,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();

            let lp_pol = policy::LpBridgePolicy::default();
            let req = session::LpRequest::from_policy(&lp_pol);

            let mut direct_lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            let mut direct_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let session::LpOutcome::Optimal {
                safe_bound: direct_safe,
                ..
            } = direct_lp.solve(req, None, &mut direct_clk).unwrap()
            else {
                panic!("expected direct Optimal");
            };
            assert!(direct_lp.last_solve_pivots() > 0);

            let mut warm_lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            let mut warm_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let warm_out = warm_lp
                .presolve_warm_start(req, 0, None, &mut warm_clk)
                .unwrap();
            assert!(
                warm_out.applied_warm,
                "expected presolve_warm_start for blocks={blocks}"
            );
            assert!(warm_out.red_pivots > 0 || blocks == 1);

            let session::LpOutcome::Optimal {
                safe_bound: warm_safe,
                ..
            } = warm_lp.solve(req, None, &mut warm_clk).unwrap()
            else {
                panic!("expected warm Optimal");
            };
            assert_eq!(warm_safe.unwrap().value(), direct_safe.unwrap().value());
            assert!(
                warm_lp.last_solve_pivots() <= 2,
                "blocks={blocks} polish pivots = {}",
                warm_lp.last_solve_pivots()
            );

            // Second call after solve must be a no-op (session already ran pivots).
            let second_warm = warm_lp
                .presolve_warm_start(req, 0, None, &mut warm_clk)
                .unwrap();
            assert!(!second_warm.applied_warm);
        }
    }

    #[test]
    fn presolve_warm_start_uncrushes_partial_budget_basis_and_supports_active_obj_slot() {
        for blocks in [6_usize, 10] {
            let mut mb = builder::Builder::new();
            let mut obj0 = Vec::new();
            let mut obj1 = Vec::new();
            let mut coupling = Vec::new();
            let mut xs = Vec::new();
            let mut ys = Vec::new();

            for b_idx in 0..blocks {
                let x = mb
                    .add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap();
                let y = mb
                    .add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap();
                let p1 = mb
                    .add_column(
                        column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap();
                let p2 = mb
                    .add_column(
                        column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap();
                let free_s = mb
                    .add_column(
                        column::Column::bounded(-50, 50, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap();

                // Singleton + parallel + coupling so presolve shrinks the LP meaningfully while
                // keeping a multi-pivot reduced model.
                mb.add_linear_domain(
                    vec![(x, 2)],
                    domain::Range::AtMost(14),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .unwrap();
                mb.add_linear_domain(
                    vec![(free_s, 1), (x, 1)],
                    domain::Range::Equal(8),
                    constraint::Origin::Model(constraint::Tag::new(1)),
                )
                .unwrap();
                mb.add_linear_domain(
                    vec![(x, 1), (p1, 1), (p2, 1)],
                    domain::Range::AtLeast(5),
                    constraint::Origin::Model(constraint::Tag::new(2)),
                )
                .unwrap();
                mb.add_linear_domain(
                    vec![(y, 1), (p1, 2), (p2, 2)],
                    domain::Range::AtLeast(7),
                    constraint::Origin::Model(constraint::Tag::new(3)),
                )
                .unwrap();
                let w = i64::try_from(b_idx + 1).unwrap();
                obj0.extend([(x, 3 + w), (y, 5), (p1, 2), (p2, 2), (free_s, 1)]);
                obj1.extend([(x, 2), (y, 7 + w), (p1, 4), (p2, 4), (free_s, 1)]);
                coupling.push((x, 1));
                coupling.push((y, 1));
                xs.push(x);
                ys.push(y);
            }
            for win in xs.windows(2).chain(ys.windows(2)) {
                if let [a, b] = *win {
                    mb.add_linear_domain(
                        vec![(a, 1), (b, 1)],
                        domain::Range::AtLeast(5),
                        constraint::Origin::Model(constraint::Tag::new(4)),
                    )
                    .unwrap();
                }
            }
            mb.add_linear_domain(
                coupling,
                domain::Range::AtLeast(i64::try_from(blocks * 4).unwrap()),
                constraint::Origin::Model(constraint::Tag::new(5)),
            )
            .unwrap();

            mb.add_level(
                objective::Sense::Minimize,
                obj0,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            mb.add_level(
                objective::Sense::Minimize,
                obj1,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let lp_pol = policy::LpBridgePolicy::default();
            let full_req = session::LpRequest::from_policy(&lp_pol);

            // (a) Full reduced warm start on `active_obj_slot = 1`.
            let mut direct_s1 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            direct_s1.activate_objective(1).unwrap();
            let mut d_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let session::LpOutcome::Optimal {
                safe_bound: direct_safe_s1,
                ..
            } = direct_s1.solve(full_req, None, &mut d_clk).unwrap()
            else {
                panic!("expected direct slot-1 Optimal");
            };

            let mut full_warm = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            full_warm.activate_objective(1).unwrap();
            let mut fw_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let fw_out = full_warm
                .presolve_warm_start(full_req, 1, None, &mut fw_clk)
                .unwrap();
            assert!(fw_out.applied_warm, "blocks={blocks} slot 1 warm start");
            assert!(
                fw_out.red_pivots >= 2,
                "blocks={blocks} red_pivots={}",
                fw_out.red_pivots
            );
            let session::LpOutcome::Optimal {
                safe_bound: fw_safe,
                ..
            } = full_warm.solve(full_req, None, &mut fw_clk).unwrap()
            else {
                panic!("expected warm slot-1 Optimal");
            };
            assert_eq!(fw_safe.unwrap().value(), direct_safe_s1.unwrap().value());
            assert!(full_warm.last_solve_pivots() <= 2);

            // (b) Budget-stopped partial uncrushing: cap `red_sess` mid-solve (`Cause::Budget`
            // after `>= 1` pivot) and confirm uncrushed partial basis still lets `primary_lp.solve`
            // certify exact slot-1 optimality.
            let total_warm_ticks = fw_clk.spent_sub_ticks();
            let red_ticks = total_warm_ticks.saturating_sub(fw_out.presolve_sub_ticks);
            // Sweep tight caps near `presolve_sub_ticks + red_ticks / 2` to catch mid-solve Budget.
            let mut observed_partial = false;
            for num in [1_u64, 2, 3] {
                let tight_sub = fw_out
                    .presolve_sub_ticks
                    .saturating_add((red_ticks.saturating_mul(num) / 4).max(1));
                let tight_req = session::LpRequest {
                    work: policy::DetBudget::from_sub_ticks(tight_sub),
                    ..full_req
                };
                let mut part_lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
                part_lp.activate_objective(1).unwrap();
                let mut p_clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let part_out = part_lp
                    .presolve_warm_start(tight_req, 1, None, &mut p_clk)
                    .unwrap();
                if part_out.applied_warm
                    && part_out.red_pivots > 0
                    && part_out.red_pivots < fw_out.red_pivots
                {
                    observed_partial = true;
                }
                let session::LpOutcome::Optimal {
                    safe_bound: p_safe, ..
                } = part_lp.solve(full_req, None, &mut p_clk).unwrap()
                else {
                    panic!("expected partial warm polish Optimal");
                };
                assert_eq!(p_safe.unwrap().value(), direct_safe_s1.unwrap().value());
            }
            assert!(
                observed_partial,
                "blocks={blocks} never hit Budget mid-red_sess (full red_pivots={})",
                fw_out.red_pivots
            );
        }
    }

    #[test]
    fn presolve_warm_start_skips_negligible_reduction_and_certifies_stopped_bound_ladder() {
        use milp_core::problem::{builder, column, constraint, objective};
        use milp_core::{clock, domain};

        for k in [20_usize, 40, 80] {
            // Build an LP where only 1 column/row out of `k` reduces (< 5% reduction, 0 activity
            // tightenings) and confirm `presolve_warm_start` skips duplicate `red_sess` solving.
            let mut mb = builder::Builder::new();
            let mut vars = Vec::with_capacity(k + 1);
            for idx in 0..=k {
                let col = if idx == 0 {
                    column::Column::bounded(3, 3, column::Integrality::Continuous).unwrap()
                } else {
                    column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap()
                };
                vars.push(mb.add_column(col).unwrap());
            }
            for win in vars.get(1..).unwrap_or(&[]).windows(2) {
                if let [a, b] = *win {
                    mb.add_linear_domain(
                        vec![(a, 1), (b, 2)],
                        domain::Range::AtLeast(3),
                        constraint::Origin::Model(constraint::Tag::new(0)),
                    )
                    .unwrap();
                }
            }
            let obj: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, i64::try_from(1 + (i % 5)).unwrap_or(1)))
                .collect();
            mb.add_level(
                objective::Sense::Minimize,
                obj,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let lp_pol = policy::LpBridgePolicy::default();
            let req = session::LpRequest::from_policy(&lp_pol);
            let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            // Cold session with no iterate must return `Ok(None)` without factoring LU.
            assert!(
                lp.certify_stopped_bound(None, None, &mut clk)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(clk.spent_sub_ticks(), 0);

            let out = lp.presolve_warm_start(req, 0, None, &mut clk).unwrap();
            assert!(
                !out.applied_warm,
                "k={k}: <5% reduction must skip duplicate red_sess"
            );
            assert_eq!(out.red_pivots, 0);
            let spent_after_first = clk.spent_sub_ticks();
            let out2 = lp.presolve_warm_start(req, 0, None, &mut clk).unwrap();
            assert!(!out2.applied_warm);
            assert_eq!(out2.presolve_sub_ticks, 0);
            assert_eq!(clk.spent_sub_ticks(), spent_after_first);

            // Also verify `certify_stopped_bound` recovers an exact safe dual bound when `solve`
            // stops short at a tight pivot cap under `Direct` mode, and aborts cleanly on cancel.
            let tight_req = session::LpRequest {
                pivots: policy::PositiveCount::const_new(1),
                bound_mode: policy::BoundEvalMode::Direct,
                ..req
            };
            let lp_out = lp.solve(tight_req, None, &mut clk).unwrap();
            assert!(matches!(lp_out, session::LpOutcome::Unsolved { .. }));

            let cancelled = std::sync::atomic::AtomicBool::new(true);
            let before_cancel = clk.spent_sub_ticks();
            assert!(
                lp.certify_stopped_bound(None, Some(&cancelled), &mut clk)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(clk.spent_sub_ticks(), before_cancel);

            let certified = lp.certify_stopped_bound(None, None, &mut clk).unwrap();
            assert!(
                certified.is_some(),
                "k={k}: certify_stopped_bound must yield an exact safe dual bound"
            );
        }

        // Verify `remaining_sub_ticks == Some(0)` prevents auxiliary `root_bound_with_clock`
        // execution past exhausted budget when free-column steering refuses direct correction.
        let mut fb = builder::Builder::new();
        let f0 = fb
            .add_column(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        let f1 = fb
            .add_column(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        let b2 = fb
            .add_column(column::Column::bounded(0, 5, column::Integrality::Continuous).unwrap())
            .unwrap();
        fb.add_linear_domain(
            vec![(f0, 1), (f1, 1), (b2, 1)],
            domain::Range::Equal(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        fb.add_level(
            objective::Sense::Minimize,
            vec![(f0, 1), (f1, 2), (b2, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let fprob = fb.build().unwrap();
        let flp_pol = policy::LpBridgePolicy::default();
        let freq = session::LpRequest {
            pivots: policy::PositiveCount::const_new(1),
            bound_mode: policy::BoundEvalMode::Direct,
            ..session::LpRequest::from_policy(&flp_pol)
        };
        let mut flp = session::LpSession::from_problem(&fprob, flp_pol).unwrap();
        let mut fclk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let fout = flp.solve(freq, None, &mut fclk).unwrap();
        if matches!(fout, session::LpOutcome::Unsolved { bound: None, .. }) {
            let before = fclk.spent_sub_ticks();
            assert!(
                flp.certify_stopped_bound(Some(0), None, &mut fclk)
                    .unwrap()
                    .is_none()
            );
            assert!(fclk.spent_sub_ticks() >= before);
        }
    }

    #[test]
    fn certify_stopped_bound_enforces_aux_cap_and_prefix_invariance_across_ladder() {
        for n in [8_usize, 16, 32] {
            let mut fb = builder::Builder::new();
            let mut free_vars = Vec::with_capacity(n);
            for _ in 0..n {
                free_vars.push(
                    fb.add_column(
                        column::Column::sided(
                            column::Side::Free,
                            column::Side::Free,
                            column::Integrality::Continuous,
                        )
                        .unwrap(),
                    )
                    .unwrap(),
                );
            }
            let b = fb
                .add_column(
                    column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                )
                .unwrap();
            for i in 0..n {
                let v0 = *free_vars.get(i).unwrap();
                let v1 = *free_vars.get((i + 1) % n).unwrap();
                fb.add_linear_domain(
                    vec![(v0, 3), (v1, 2), (b, 1)],
                    domain::Range::Equal(i64::try_from(i + 2).unwrap()),
                    constraint::Origin::Model(constraint::Tag::new(u32::try_from(i).unwrap())),
                )
                .unwrap();
            }
            let mut obj: Vec<_> = free_vars
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, i64::try_from((i % 5) + 1).unwrap()))
                .collect();
            obj.push((b, 2));
            fb.add_level(
                objective::Sense::Minimize,
                obj,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = fb.build().unwrap();
            let lp_pol = policy::LpBridgePolicy::default();
            let req = session::LpRequest {
                pivots: policy::PositiveCount::const_new(1),
                bound_mode: policy::BoundEvalMode::Direct,
                ..session::LpRequest::from_policy(&lp_pol)
            };

            let run_once = |rem: Option<u64>| {
                let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
                let out = lp.solve(req, None, &mut clk).unwrap();
                assert!(matches!(
                    out,
                    session::LpOutcome::Unsolved { bound: None, .. }
                ));
                let before = clk.spent_sub_ticks();
                let certified = lp.certify_stopped_bound(rem, None, &mut clk).unwrap();
                let spent = clk.spent_sub_ticks().saturating_sub(before);
                (certified.map(|s| s.value()), spent)
            };

            let large_1 = Some(policy::DetBudget::from_ticks(1_024).sub_ticks());
            let large_2 = Some(policy::DetBudget::from_ticks(4_096).sub_ticks());
            let (val_1, spent_1) = run_once(large_1);
            let (val_2, spent_2) = run_once(large_2);
            let (val_unlim, spent_unlim) = run_once(None);

            assert_eq!(val_1, val_2, "n={n}: L vs 4L bound mismatch");
            assert_eq!(val_1, val_unlim, "n={n}: L vs Unlimited bound mismatch");
            assert_eq!(spent_1, spent_2, "n={n}: L vs 4L work mismatch");
            assert_eq!(spent_1, spent_unlim, "n={n}: L vs Unlimited work mismatch");

            let aux_cap = policy::DetBudget::from_ticks(256).sub_ticks();
            let slack = policy::DetBudget::from_ticks(32).sub_ticks();
            assert!(
                spent_1 <= aux_cap.saturating_add(slack),
                "n={n}: certify_stopped_bound spent {spent_1} above 256-tick cap {aux_cap} + slack {slack}"
            );
        }
    }

    #[test]
    fn deactivate_unrepresentable_dynamic_cut_compacts_cleanly() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 1_i64 << 40).expect("x0");
        let x1 = mb.add_integer(0, 10).expect("x1");
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("base_row");
        mb.add_level(
            objective::Sense::Minimize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = mb.build().expect("prob");
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).expect("lp");
        let req = session::LpRequest::from_policy(&lp_pol);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        // Dynamic cut with implied box activity (1 << 20) * (1 << 40) = 2^60 > 2^53 (Bounds::LIMIT):
        // simplex::deactivate returns DeactivationError::Unrepresentable, so both dynamic-cut
        // deactivation entrypoints must fall back to compact_dynamic_cuts and stay solvable.
        let big_terms = [(x0, 1_i64 << 20), (x1, 1)];
        let mark_before = lp.dynamic_cut_mark();
        let ids = lp
            .append_integer_rows(&[(&big_terms, domain::Range::AtMost(1_i64 << 30))])
            .expect("append");
        let cut_id = ids.into_iter().flatten().next().expect("cut_id");
        lp.deactivate_dynamic_cuts(&[cut_id])
            .expect("deactivate_dynamic_cuts must compact unrepresentable row cleanly");
        assert_eq!(lp.dynamic_cut_count(), 0);
        assert_eq!(lp.dynamic_cut_mark(), mark_before);

        let ids2 = lp
            .append_integer_rows(&[(&big_terms, domain::Range::AtMost(1_i64 << 30))])
            .expect("append2");
        assert!(ids2.into_iter().flatten().next().is_some());
        lp.deactivate_dynamic_cuts_since(mark_before)
            .expect("deactivate_dynamic_cuts_since must compact unrepresentable row cleanly");
        assert_eq!(lp.dynamic_cut_count(), 0);
        assert_eq!(lp.dynamic_cut_mark(), mark_before);

        match lp.solve(req, None, &mut clk).expect("solve") {
            session::LpOutcome::Optimal { safe_bound, .. } => {
                assert_eq!(safe_bound.unwrap().value().floor(), Some(1));
            }
            other => panic!("expected Optimal after compaction, got {other:?}"),
        }
    }

    #[test]
    fn deactivate_unrepresentable_dynamic_cut_resets_bounds_and_preserves_surviving_cuts() {
        for (extra_cols, n_surviving) in [(0_usize, 1_usize), (2, 2), (5, 3)] {
            let run_case = || {
                let mut mb = builder::Builder::new();
                let x0 = mb.add_integer(0, 1_i64 << 40).expect("x0");
                let x1 = mb.add_integer(0, 20).expect("x1");
                let mut extras = Vec::with_capacity(extra_cols);
                for _ in 0..extra_cols {
                    extras.push(mb.add_integer(0, 10).expect("extra"));
                }
                mb.add_linear_domain(
                    vec![(x0, 1), (x1, 1)],
                    domain::Range::Between(domain::Between::new(1, 200).expect("between")),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .expect("r0");
                for &ex in &extras {
                    mb.add_linear_domain(
                        vec![(ex, 1), (x1, 1)],
                        domain::Range::AtLeast(1),
                        constraint::Origin::Model(constraint::Tag::new(1)),
                    )
                    .expect("extra_row");
                }
                let mut obj_terms = vec![(x0, 2), (x1, 1)];
                for &ex in &extras {
                    obj_terms.push((ex, 1));
                }
                mb.add_level(
                    objective::Sense::Minimize,
                    obj_terms,
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .expect("obj");
                let prob = mb.build().expect("prob");

                let lp_pol = policy::LpBridgePolicy::default();
                let mut lp = session::LpSession::from_problem(&prob, lp_pol).expect("lp");
                let req =
                    session::LpRequest::from_policy(&lp_pol).with_reduced_costs(policy::Switch::On);
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

                // Tighten column bound (x0 <= 0) and restrict linear row 0 (<= 50), simulating an
                // active worker node before compaction.
                let _ = lp
                    .tighten_column(x0, domain::Side::Upper, 0)
                    .expect("tighten_lo");
                let _ = lp
                    .restrict_linear_row(0, domain::Side::Upper, 50)
                    .expect("restrict");
                let old_trail_mark = lp.mark();

                // Append surviving Global + NodeLocal cuts with distinct RowRefs.
                let mut surviving_ids = Vec::with_capacity(n_surviving);
                let mut expected_refs = Vec::with_capacity(n_surviving);
                for k in 0..n_surviving {
                    let terms = [(x0, 1_i64), (x1, 1)];
                    let rhs = domain::Range::AtLeast(4 + i64::try_from(k).expect("k"));
                    let dyn_id = if k == 0 {
                        lp.append_global_integer_row(&terms, rhs).expect("global")
                    } else {
                        lp.append_integer_row(&terms, rhs).expect("local")
                    };
                    let rref = row_origin::RowRef::Pool(row_origin::PoolRef::new(
                        u32::try_from(100 + k).expect("k"),
                    ));
                    lp.set_dynamic_cut_ref(dyn_id, rref);
                    surviving_ids.push(dyn_id);
                    expected_refs.push(Some(rref));
                }

                // Solve before adding/deactivating unrepresentable cut to populate basis/reduced costs,
                // then capture a basis hold so pending copy debt is non-zero before compaction.
                let pre = lp.solve(req, None, &mut clk).expect("pre_solve");
                assert!(matches!(pre, session::LpOutcome::Optimal { .. }));
                assert!(lp.last_reduced_costs().is_some());
                let _hold = lp.hold();

                // Add a representable interior node-local cut + an unrepresentable cut.
                let rep_cut = lp
                    .append_integer_row(&[(x0, 1), (x1, 2)], domain::Range::AtLeast(5))
                    .expect("rep");
                let big_terms = [(x0, 1_i64 << 20), (x1, 1)];
                let unrep_cut = lp
                    .append_integer_row(&big_terms, domain::Range::AtMost(1_i64 << 30))
                    .expect("unrep");

                // Mixed batch deactivation triggers compaction: resets bounds to LoweredModel while
                // preserving surviving cuts and pool RowRefs.
                let spent_before_compact = clk.spent_sub_ticks();
                lp.deactivate_dynamic_cuts(&[rep_cut, unrep_cut])
                    .expect("mixed deactivation must compact cleanly");
                assert_eq!(lp.dynamic_cut_count(), n_surviving);
                assert_eq!(lp.active_dynamic_cut_refs(), expected_refs);
                assert!(lp.last_reduced_costs().is_none());
                assert!(lp.undo(old_trail_mark).is_err());

                // LoweredModel bounds restored so sibling branch `x0 <= 1` never fails with Widens.
                let b_x0 = lp.column_bounds(x0).expect("x0_bounds");
                assert_eq!(
                    (b_x0.lower(), b_x0.upper()),
                    (0, 1_i64 << 40),
                    "extra_cols={extra_cols} n_surviving={n_surviving}"
                );
                let b_r0 = lp.linear_row_bounds(0).expect("r0_bounds");
                assert_eq!(
                    b_r0.upper(),
                    200,
                    "extra_cols={extra_cols} n_surviving={n_surviving}"
                );
                let _ = lp
                    .tighten_column(x0, domain::Side::Upper, 1)
                    .expect("sibling upper=1 must succeed after compaction reset");
                let _ = lp
                    .tighten_column(x0, domain::Side::Lower, 1)
                    .expect("sibling lower=1 must succeed");

                // Also verify deactivate_dynamic_cuts_since on an unrepresentable cut after mark.
                let mark_before_unrep2 = lp.dynamic_cut_mark();
                let unrep_2 = lp
                    .append_integer_row(&big_terms, domain::Range::AtMost(1_i64 << 30))
                    .expect("unrep_2");
                assert_ne!(Some(unrep_2), surviving_ids.first().copied());
                lp.deactivate_dynamic_cuts_since(mark_before_unrep2)
                    .expect("since deactivation must compact cleanly");
                assert_eq!(lp.dynamic_cut_count(), n_surviving);
                assert_eq!(lp.active_dynamic_cut_refs(), expected_refs);
                assert_eq!(lp.column_bounds(x0).expect("x0_b2").upper(), 1_i64 << 40);
                assert_eq!(lp.linear_row_bounds(0).expect("r0_b2").upper(), 200);

                // Re-apply node bound and solve; check dynamic_row_statuses + DetClock accounting.
                let _ = lp
                    .tighten_column(x0, domain::Side::Lower, 3)
                    .expect("reapply x0 >= 3");
                let post = lp.solve(req, None, &mut clk).expect("post_solve");
                assert_eq!(lp.dynamic_row_statuses().len(), n_surviving);
                let spent_after_solve = clk.spent_sub_ticks();
                assert!(
                    spent_after_solve > spent_before_compact,
                    "compaction + solve must advance DetClock"
                );
                let bound_val = match post {
                    session::LpOutcome::Optimal { safe_bound, .. } => safe_bound
                        .expect("safe_bound")
                        .value()
                        .floor()
                        .expect("floor"),
                    other => panic!("expected Optimal post-compaction, got {other:?}"),
                };
                assert!(
                    bound_val >= 7,
                    "post bound {bound_val} violated x0 >= 3 and surviving cuts"
                );
                (bound_val, spent_after_solve)
            };

            let first = run_case();
            let second = run_case();
            assert_eq!(first, second, "compaction path must be bit-deterministic");
        }
    }

    #[test]
    fn basic_mip_columns_matches_optimal_tableau_across_width_ladder() {
        use milp_core::problem::{builder, column, constraint, objective};
        use milp_core::{clock, domain};

        for cols in [4_usize, 16, 64] {
            let mut mb = builder::Builder::new();
            let mut vars = Vec::with_capacity(cols);
            for _ in 0..cols {
                vars.push(
                    mb.add_column(
                        column::Column::bounded(0, 10, column::Integrality::Integer).unwrap(),
                    )
                    .unwrap(),
                );
            }
            let t0: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1)))
                .collect();
            let t1: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from(cols - i).unwrap_or(1)))
                .collect();
            mb.add_linear_domain(
                t0,
                domain::Range::AtLeast(10),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            mb.add_linear_domain(
                t1,
                domain::Range::AtMost(25),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .unwrap();
            let obj: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from((i % 5) + 1).unwrap_or(1)))
                .collect();
            mb.add_level(
                objective::Sense::Minimize,
                obj,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let lp_pol = policy::LpBridgePolicy::default();
            let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            let req = session::LpRequest::from_policy(&lp_pol);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            assert!(matches!(
                lp.solve(req, None, &mut clk).unwrap(),
                session::LpOutcome::Optimal { .. }
            ));

            assert_eq!(lp.basic_row_count(), 2);
            let mut expected: Vec<u32> = lp
                .tableau(&prob)
                .unwrap()
                .col_statuses
                .iter()
                .enumerate()
                .filter(|&(_, &st)| st == Some(crate::lp_bridge::basis::BasisStatus::Basic))
                .map(|(i, _)| u32::try_from(i).unwrap())
                .collect();
            expected.sort_unstable();
            let mut got: Vec<u32> = lp.basic_mip_columns().map(|c| c.get()).collect();
            got.sort_unstable();
            assert_eq!(got, expected, "cols={cols}");
        }
    }

    #[test]
    fn exact_primal_vertex_matches_bounds_and_equations_across_width_ladder() {
        use milp_core::problem::{builder, column, constraint, objective};
        use milp_core::{clock, domain};
        use milp_exact::{linear, number};

        for cols in [4_usize, 16, 64] {
            let mut mb = builder::Builder::new();
            let int_v = mb.add_binary().unwrap();
            let mut cont_vars = Vec::with_capacity(cols);
            for _ in 0..cols {
                cont_vars.push(
                    mb.add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap(),
                );
            }
            let mut t0 = vec![(int_v, 3_i64)];
            for (i, &c) in cont_vars.iter().enumerate() {
                t0.push((c, i64::try_from((i % 4) + 1).unwrap_or(1)));
            }
            mb.add_linear_domain(
                t0.clone(),
                domain::Range::AtLeast(15),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            let mut t1 = vec![(int_v, 1_i64)];
            for (i, &c) in cont_vars.iter().enumerate() {
                t1.push((c, i64::try_from(((i + 2) % 3) + 1).unwrap_or(1)));
            }
            mb.add_linear_domain(
                t1.clone(),
                domain::Range::AtMost(20),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .unwrap();
            let obj: Vec<_> = cont_vars
                .iter()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from((i % 5) + 1).unwrap_or(1)))
                .collect();
            mb.add_level(
                objective::Sense::Minimize,
                obj,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let km = model::Model::from_problem(&prob).unwrap();
            let lp_pol = policy::LpBridgePolicy::default();
            let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            let req = session::LpRequest::from_policy(&lp_pol);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            assert!(matches!(
                lp.solve(req, None, &mut clk).unwrap(),
                session::LpOutcome::Optimal { .. }
            ));

            let vertex = lp
                .exact_primal_vertex(&km, linear::Limit::Steps(20_000), None, &mut clk)
                .unwrap();
            assert_eq!(vertex.len(), 1 + cols);

            let act0: number::Rational = t0
                .iter()
                .map(|&(c, a)| {
                    vertex.get(c.slot()).unwrap() * &number::Rational::from(i128::from(a))
                })
                .fold(number::Rational::zero(), |acc, x| acc + x);
            assert!(act0 >= number::Rational::from(15_i128), "cols={cols}");
            let act1: number::Rational = t1
                .iter()
                .map(|&(c, a)| {
                    vertex.get(c.slot()).unwrap() * &number::Rational::from(i128::from(a))
                })
                .fold(number::Rational::zero(), |acc, x| acc + x);
            assert!(act1 <= number::Rational::from(20_i128), "cols={cols}");
        }
    }

    #[test]
    fn node_lp_fast_probe_and_basis_epoch_carry_continuity() {
        for depth in [1_usize, 4, 16] {
            let blocks = depth.saturating_add(6);
            let mut mb = builder::Builder::new();
            let z = mb
                .add_column(
                    column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                )
                .unwrap();
            let mut xs = Vec::with_capacity(blocks);
            let mut obj_terms = vec![(z, 1_i64)];
            for b in 0..blocks {
                let x = mb
                    .add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap();
                let y = mb
                    .add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap(),
                    )
                    .unwrap();
                mb.add_linear_domain(
                    vec![(x, 2), (y, 1)],
                    domain::Range::AtLeast(2),
                    constraint::Origin::Model(constraint::Tag::new(u32::try_from(b).unwrap_or(0))),
                )
                .unwrap();
                obj_terms.push((x, 1));
                obj_terms.push((y, 3));
                xs.push(x);
            }
            mb.add_level(
                objective::Sense::Minimize,
                obj_terms,
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();

            let lp_pol = policy::LpBridgePolicy::default();
            let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            let req = session::LpRequest::from_policy(&lp_pol);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

            assert!(matches!(
                lp.solve(req, None, &mut clk).unwrap(),
                session::LpOutcome::Optimal { .. }
            ));
            let root_basis = lp.capture_basis(basis::CaptureWeights::Include);
            assert!(lp.has_loaded_basis());

            // Simulate plunging `depth` steps along tight bounds (`x_d >= 1`).
            for d in 0..depth {
                let Some(&x_d) = xs.get(d) else {
                    break;
                };
                let _ = lp.tighten_column(x_d, domain::Side::Lower, 1).unwrap();
            }
            let depth_mark = lp.mark();
            let depth_hold = lp.hold();

            // 1. Zero-pivot warm solve preserves basis epoch and keeps `loaded_basis`.
            let epoch_0 = lp.basis_epoch();
            let _ = lp.tighten_column(z, domain::Side::Upper, 5).unwrap();
            assert!(matches!(
                lp.solve(req, None, &mut clk).unwrap(),
                session::LpOutcome::Optimal { .. }
            ));
            assert_eq!(lp.last_solve_pivots(), 0, "depth={depth}");
            assert_eq!(lp.basis_epoch(), epoch_0, "depth={depth}");
            assert!(lp.has_loaded_basis(), "depth={depth}");
            lp.undo(depth_mark).unwrap();

            // 2. Single dual pivot warm probe succeeds cleanly and carries basis cache.
            let Some(&x_one) = xs.get(depth) else {
                panic!("missing block at index {depth}");
            };
            let _ = lp.tighten_column(x_one, domain::Side::Upper, 0).unwrap();
            assert!(matches!(
                lp.solve(req, None, &mut clk).unwrap(),
                session::LpOutcome::Optimal { .. }
            ));
            assert_eq!(lp.last_solve_pivots(), 1, "depth={depth}");
            assert!(lp.has_loaded_basis(), "depth={depth}");
            lp.undo(depth_mark).unwrap();
            lp.resume(&depth_hold).unwrap();

            // 3. Multi-pivot warm re-solve (>= 5 pivots) reaches optimality cleanly.
            for offset in 0..5_usize {
                if let Some(&x_b) = xs.get(depth.saturating_add(offset)) {
                    let _ = lp.tighten_column(x_b, domain::Side::Upper, 0).unwrap();
                }
            }
            assert!(matches!(
                lp.solve(req, None, &mut clk).unwrap(),
                session::LpOutcome::Optimal { .. }
            ));
            assert!(lp.last_solve_pivots() >= 5, "depth={depth}");
            assert!(lp.has_loaded_basis(), "depth={depth}");
            lp.undo(depth_mark).unwrap();
            lp.resume(&depth_hold).unwrap();

            // 4. Tier-0 crossed bound (`k = 1`) proves Infeasible with zero LU refactors or pivots.
            let factors_before = lp.counters().touched.linear.factor;
            let pivots_before = lp.counters().pivots;
            let _ = lp.tighten_column(z, domain::Side::Upper, 1).unwrap();
            let _ = lp.tighten_column(z, domain::Side::Lower, 2).unwrap();
            let crossed = lp.solve(req, None, &mut clk).unwrap();
            assert!(
                matches!(
                    crossed,
                    session::LpOutcome::Infeasible { verified: true, .. }
                ),
                "depth={depth}: got {crossed:?}"
            );
            assert_eq!(
                lp.counters().touched.linear.factor,
                factors_before,
                "depth={depth}"
            );
            assert_eq!(lp.counters().pivots, pivots_before, "depth={depth}");
            lp.undo(depth_mark).unwrap();

            // 5. Cut insertion invalidates `loaded_basis` and advances `structure_epoch`.
            lp.load_basis_or_adapt(&root_basis).unwrap();
            assert!(lp.has_loaded_basis());
            let struct_before = lp.structure_epoch();
            let _ = lp
                .append_integer_row(&[(z, 1)], domain::Range::AtLeast(1))
                .unwrap();
            assert!(lp.structure_epoch() > struct_before, "depth={depth}");
            assert!(!lp.has_loaded_basis(), "depth={depth}");
        }
    }
}
