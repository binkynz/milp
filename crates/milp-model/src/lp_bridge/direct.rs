//! One-shot dual simplex model lowering and stateless relaxation solving.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_rational::BigRational;
use thiserror::Error;

use milp_core::{clock, domain, problem};
use milp_exact::{number, value};
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{bound, cert, model as simplex_model, policy as simplex_policy, session, solve};

use crate::kernel::model;
use crate::lp_bridge::{basis, verify};
use crate::policy;

/// Errors raised when lowering a MIP model or running a direct LP solve.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DirectError {
    /// Lowering the source [`problem::Problem`] into [`model::Model`] failed.
    #[error("failed to prepare canonical kernel model: {error}")]
    KernelModel {
        /// Canonical model lowering error.
        #[from]
        error: model::ModelError,
    },
    /// Column bounds or domain limits were rejected.
    #[error("domain bound error during LP lowering: {error}")]
    Domain {
        /// Underlying domain error.
        #[from]
        error: domain::DomainError,
    },
    /// Linear term aggregation or coefficient validation failed.
    #[error("linear term validation failed: {error}")]
    Terms {
        /// Underlying term error.
        #[from]
        error: simplex_model::term::Error,
    },
    /// Simplex model builder rejected a column, objective, or row.
    #[error("simplex model builder rejected entry: {error}")]
    Builder {
        /// Underlying builder error.
        #[from]
        error: simplex_model::builder::Error,
    },
    /// Simplex solver engine reported a call error.
    #[error("simplex solver returned an error: {error}")]
    Simplex {
        /// Underlying solver error.
        #[from]
        error: solve::Error,
    },
    /// Exact bound or certificate verification rejected the relaxation result.
    #[error("LP verification rejected relaxation output: {error}")]
    Verify {
        /// Underlying verification error.
        #[from]
        error: verify::VerifyError,
    },
    /// Requested objective slot did not exist in the lowered simplex model.
    #[error("objective level slot {slot} exceeds lowered objectives ({available})")]
    InvalidObjectiveSlot {
        /// Requested level index.
        slot: usize,
        /// Available objectives count.
        available: usize,
    },
    /// Simplex returned an unexpected outcome variant.
    #[error("simplex returned an unsupported outcome status")]
    UnexpectedOutcome,
    /// Auxiliary or leaf multiplier exponent exceeded supported rational conversion bounds.
    #[error("simplex multiplier exponent exceeded exact conversion limit")]
    MultiplierExponentOverflow,
    /// Auxiliary or leaf multiplier referenced an unmapped simplex row identifier.
    #[error("simplex multiplier referenced an unknown model row")]
    UnknownRowReference,
}

/// Maximum absolute integer coefficient magnitude accepted by auxiliary continuous LP builders.
pub const AUX_COEFF_LIMIT: i64 = simplex_model::term::Coefficient::LIMIT;

/// Opaque auxiliary LP column handle paired with its dense slot index.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AuxColId {
    simplex: simplex_model::column::Id,
    slot: usize,
}

impl AuxColId {
    /// Returns the dense zero-based column index assigned during [`AuxLpBuilder::column`].
    #[must_use]
    pub const fn slot(self) -> usize {
        self.slot
    }
}

/// Staged column-and-objective builder for continuous auxiliary LP subproblems.
pub struct AuxLpBuilder {
    inner: simplex_model::builder::Builder<simplex_model::builder::Pending>,
    cols: Vec<simplex_model::column::Id>,
}

impl Default for AuxLpBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl AuxLpBuilder {
    /// Creates an empty auxiliary LP builder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: simplex_model::builder::Builder::new(),
            cols: Vec::new(),
        }
    }

    /// Appends a bounded or steered auxiliary variable returning its [`AuxColId`].
    pub fn column(&mut self, bounds: domain::Bounds) -> Result<AuxColId, DirectError> {
        let sid = self.inner.column(bounds)?;
        let slot = self.cols.len();
        self.cols.push(sid);

        Ok(AuxColId { simplex: sid, slot })
    }

    /// Commits minimization objective `terms` and advances into row construction.
    pub fn objective(self, terms: Vec<(AuxColId, i64)>) -> Result<AuxLpRowBuilder, DirectError> {
        let mapped = terms.into_iter().map(|(c, v)| (c.simplex, v));
        let st = simplex_model::term::Terms::from_values(mapped)?;
        let (rows, _) = self
            .inner
            .objective(st)
            .map_err(|rej| DirectError::Builder { error: rej.error() })?;

        Ok(AuxLpRowBuilder {
            inner: rows,
            cols: self.cols,
        })
    }
}

/// Staged row builder for continuous auxiliary LP subproblems.
pub struct AuxLpRowBuilder {
    inner: simplex_model::builder::Builder<simplex_model::builder::Objectives>,
    cols: Vec<simplex_model::column::Id>,
}

impl AuxLpRowBuilder {
    /// Appends one linear constraint row `terms in range`.
    pub fn row(
        &mut self,
        terms: Vec<(AuxColId, i64)>,
        range: domain::Range,
    ) -> Result<(), DirectError> {
        let mapped = terms.into_iter().map(|(c, v)| (c.simplex, v));
        let st = simplex_model::term::Terms::from_values(mapped)?;
        let _ = self.inner.row(st, range)?;

        Ok(())
    }

    /// Finalizes the immutable [`AuxLpModel`].
    #[must_use]
    pub fn build(self) -> AuxLpModel {
        AuxLpModel {
            model: Arc::new(self.inner.build()),
            cols: self.cols,
        }
    }
}

/// Compiled auxiliary LP subproblem executed with pivot/cancellation metering.
#[derive(Clone, Debug)]
pub struct AuxLpModel {
    model: Arc<simplex_model::Model>,
    cols: Vec<simplex_model::column::Id>,
}

/// Outcome returned by [`AuxLpModel::solve`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct AuxLpOutcome {
    /// Column primal values in [`AuxColId::slot`] order when solved to optimality.
    pub values: Option<Vec<f64>>,
    /// `true` when stopped due to cooperative cancellation.
    pub cancelled: bool,
    /// Simplex pivot count spent.
    pub pivots: u64,
    /// Linear FTRAN touches accumulated.
    pub ftran: u64,
    /// Linear BTRAN touches accumulated.
    pub btran: u64,
    /// Basis update touches accumulated.
    pub update: u64,
}

impl AuxLpModel {
    /// Solves this auxiliary LP up to `max_pivots` honoring `cancel`.
    #[must_use]
    pub fn solve(&self, max_pivots: u32, cancel: Option<&clock::CancelToken>) -> AuxLpOutcome {
        let mut sub_sess = session::Session::new(
            Arc::clone(&self.model),
            simplex_policy::SimplexPolicy::default(),
        );
        let cancel_flag = cancel.map(clock::CancelToken::as_atomic);
        let mut cancelled = false;
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(max_pivots.max(1))))
            .with_bound(solve::Bound::Asked);

        let values = match sub_sess.solve_with_cancel(req, cancel_flag) {
            Ok(solve::Outcome::Optimal(view)) => Some(
                self.cols
                    .iter()
                    .map(|&sid| view.value(sid).unwrap_or(0.0))
                    .collect(),
            ),
            Ok(solve::Outcome::Unsolved(u)) if u.cause == solve::Cause::Cancelled => {
                cancelled = true;
                None
            }
            _ => None,
        };

        let counters = sub_sess.counters();

        AuxLpOutcome {
            values,
            cancelled,
            pivots: counters.pivots,
            ftran: counters.touched.linear.ftran,
            btran: counters.touched.linear.btran,
            update: counters.touched.linear.update,
        }
    }
}

/// Request parameters for certified leaf LP solve via [`solve_leaf_lp`].
#[non_exhaustive]
pub struct LeafSolveRequest<'a> {
    /// Canonical kernel model backing `lowered`.
    pub model: &'a model::Model,
    /// Lowered simplex model matching `model`.
    pub lowered: &'a LoweredModel,
    /// Active objective level identifier.
    pub active_level: problem::objective::LevelId,
    /// LP bridge policy governing simplex tolerances and budgets.
    pub lp_policy: &'a policy::LpBridgePolicy,
    /// Active node column bound tightenings `(col, side, bound)`.
    pub tightenings: &'a [(problem::column::Id, domain::Side, i64)],
    /// Optional warm-start basis snapshot.
    pub warm_state: Option<&'a basis::BasisState>,
}

impl<'a> LeafSolveRequest<'a> {
    /// Creates a [`LeafSolveRequest`].
    #[must_use]
    pub const fn new(
        model: &'a model::Model,
        lowered: &'a LoweredModel,
        active_level: problem::objective::LevelId,
        lp_policy: &'a policy::LpBridgePolicy,
        tightenings: &'a [(problem::column::Id, domain::Side, i64)],
        warm_state: Option<&'a basis::BasisState>,
    ) -> Self {
        Self {
            model,
            lowered,
            active_level,
            lp_policy,
            tightenings,
            warm_state,
        }
    }
}

/// Outcome returned by [`solve_leaf_lp`].
#[derive(Clone, Debug)]
pub enum LeafSolveOutcome {
    /// Exact dual Farkas multipliers mapped back to canonical problem constraints.
    Infeasible(Vec<(problem::constraint::Id, number::Rational)>),
    /// Optimal relaxation outcome with optional safe dual multipliers and captured basis.
    Optimal {
        /// Exact dual multipliers when reconstructed directly by simplex.
        duals: Option<Vec<(problem::constraint::Id, number::Rational)>>,
        /// Captured optimal basis snapshot.
        basis_state: Box<basis::BasisState>,
    },
    /// Leaf LP did not yield a certifiable terminal state.
    NonCertifiable(&'static str),
}

/// Lowered [`simplex_model::Model`] paired with canonical MIP column, row,
/// cardinality, and objective handle mappings.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LoweredModel {
    /// Compiled continuous LP relaxation model.
    pub simplex_model: Arc<simplex_model::Model>,
    /// Maps MIP column slot -> simplex column identifier.
    pub col_map: Vec<simplex_model::column::Id>,
    /// Maps MIP column slot -> column integrality (`Integer` vs `Continuous`).
    pub col_integrality: Vec<problem::column::Integrality>,
    /// Maps MIP linear row slot -> optional simplex row identifier (`None` if empty).
    pub linear_row_map: Vec<Option<simplex_model::row::Id>>,
    /// Maps MIP cardinality slot -> optional simplex row identifier.
    pub card_row_map: Vec<Option<simplex_model::row::Id>>,
    /// Maps level index -> simplex objective identifier.
    pub objective_ids: Vec<simplex_model::objective::Id>,
}

/// Result of a stateless direct dual simplex solve.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum DirectOutcome {
    /// Relaxation solved to optimality under the active exactness policy.
    Optimal {
        /// Steering floating-point objective value.
        objective_approx: f64,
        /// Exact safe dual lower bound (`None` when [`policy::BoundEvalMode::SteeringOnly`]).
        safe_bound: Option<bound::Safe>,
        /// Verified primal-dual status (`true` when verified via exact check).
        primal_dual_verified: bool,
        /// Column primal iterate values in canonical column slot order.
        primal: Vec<f64>,
    },
    /// Relaxation proved dual infeasibility (with verified Farkas proof).
    Infeasible {
        /// Exact verification result from [`verify::verify_farkas`].
        verified: bool,
        /// Exact positive Farkas certificate margin.
        margin: value::Value,
    },
    /// Relaxation proved an exact objective cutoff exceedence.
    Cutoff {
        /// Exact safe lower bound exceeding cutoff.
        safe_bound: bound::Safe,
    },
    /// Simplex stopped early before proving a terminal relaxation state.
    Unsolved {
        /// Stopping reason reported by dual simplex.
        cause: solve::Cause,
        /// Partial safe bound if reconstructed.
        bound: Option<bound::Safe>,
    },
}

/// Lowers [`model::Model`] into a simplex LP relaxation preserving free/steered
/// column bounds, linear constraints, cardinality inequalities, and objectives.
pub fn lower_kernel_model(km: &model::Model) -> Result<LoweredModel, DirectError> {
    let mut pb = simplex_model::builder::Builder::new();
    let mut col_map = Vec::with_capacity(km.num_cols());
    let mut col_integrality = Vec::with_capacity(km.num_cols());

    for col_spec in km.columns() {
        let bounds = domain::Bounds::steered(col_spec.lower, col_spec.upper)?;
        let lo_role = side_role(col_spec.lower);
        let hi_role = side_role(col_spec.upper);
        let steering = simplex_model::column::Steering::of(lo_role, hi_role);
        let sid = pb.steered(bounds, steering)?;
        col_map.push(sid);
        col_integrality.push(col_spec.integrality);
    }

    let mut objective_ids = Vec::with_capacity(km.levels().len().max(1));
    let first_terms = if km.levels().is_empty() {
        simplex_model::term::Terms::new(std::iter::empty())?
    } else {
        terms_to_simplex(km.level_terms(0), &col_map)?
    };
    let (mut ob, obj0) = pb
        .objective(first_terms)
        .map_err(|rej| DirectError::Builder { error: rej.error() })?;
    objective_ids.push(obj0);

    for slot in 1..km.levels().len() {
        let terms = terms_to_simplex(km.level_terms(slot), &col_map)?;
        let oid = ob.objective(terms)?;
        objective_ids.push(oid);
    }

    let mut linear_row_map = Vec::with_capacity(km.num_linear());
    for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
        let terms_slice = km.linear_terms(row_slot);
        if terms_slice.is_empty() {
            linear_row_map.push(None);
            continue;
        }
        let terms = terms_to_simplex(terms_slice, &col_map)?;
        if terms.is_empty() {
            linear_row_map.push(None);
            continue;
        }
        let rid = ob.row(terms, row_spec.range)?;
        linear_row_map.push(Some(rid));
    }

    let mut card_row_map = Vec::with_capacity(km.num_cardinalities());
    for (card_slot, card_spec) in km.cardinalities().iter().enumerate() {
        let cols_slice = km.cardinality_columns(card_slot);
        if cols_slice.is_empty() {
            card_row_map.push(None);
            continue;
        }
        let pairs = cols_slice
            .iter()
            .filter_map(|col| col_map.get(col.slot()).copied().map(|sid| (sid, 1_i64)));
        let terms = simplex_model::term::Terms::from_values(pairs)?;
        if terms.is_empty() {
            card_row_map.push(None);
            continue;
        }
        let rid = ob.row(terms, card_spec.sense.to_domain_range(card_spec.rhs))?;
        card_row_map.push(Some(rid));
    }

    Ok(LoweredModel {
        simplex_model: Arc::new(ob.build()),
        col_map,
        col_integrality,
        linear_row_map,
        card_row_map,
        objective_ids,
    })
}

/// Lowers [`problem::Problem`] into a stateless simplex LP model.
pub fn lower_problem(prob: &problem::Problem) -> Result<LoweredModel, DirectError> {
    let km = model::Model::from_problem(prob)?;

    lower_kernel_model(&km)
}

/// Configuration for a standalone direct LP relaxation solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectRequest {
    /// Active objective level slot (`0` for primary objective).
    pub obj_slot: usize,
    /// Simplex pivot ceiling.
    pub pivots: policy::PositiveCount,
    /// Deterministic [`clock::DetClock`] work limit.
    pub work_cap: policy::DetBudget,
    /// Exact bound extraction mode (`SteeringOnly`, `Direct`, `Each`, `Asked`).
    pub bound_mode: policy::BoundEvalMode,
    /// Optional objective cutoff enabling exact early cutoff pruning.
    pub cutoff: Option<i64>,
}

impl DirectRequest {
    /// Builds a direct LP solve request initialized from [`policy::LpBridgePolicy`].
    #[must_use]
    pub const fn from_policy(lp_policy: &policy::LpBridgePolicy) -> Self {
        Self {
            obj_slot: 0,
            pivots: lp_policy.max_node_pivots,
            work_cap: lp_policy.node_work_cap,
            bound_mode: lp_policy.bound_evaluation,
            cutoff: None,
        }
    }

    /// Sets the target objective slot.
    #[must_use]
    pub const fn with_objective(mut self, obj_slot: usize) -> Self {
        self.obj_slot = obj_slot;
        self
    }

    /// Overrides the exact bound reconstruction contract.
    #[must_use]
    pub const fn with_bound_mode(mut self, bound_mode: policy::BoundEvalMode) -> Self {
        self.bound_mode = bound_mode;
        self
    }

    /// Overrides pivot and deterministic work caps cleanly.
    #[must_use]
    pub const fn with_budget(
        mut self,
        pivots: policy::PositiveCount,
        work_cap: policy::DetBudget,
    ) -> Self {
        self.pivots = pivots;
        self.work_cap = work_cap;
        self
    }

    /// Sets an explicit objective cutoff.
    #[must_use]
    pub const fn with_cutoff(mut self, cutoff: Option<i64>) -> Self {
        self.cutoff = cutoff;
        self
    }
}

/// Runs a standalone exact dual simplex solve against `lowered` using
/// [`clock::DetClock`] budget metering and [`clock::DummyClockGuard`]-isolated
/// verification checks.
pub fn solve_direct(
    lowered: &LoweredModel,
    lp_policy: &policy::LpBridgePolicy,
    request: DirectRequest,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> Result<DirectOutcome, DirectError> {
    let mut sess = session::Session::new(
        Arc::clone(&lowered.simplex_model),
        lp_policy.to_simplex_policy(),
    );
    let obj_id = lowered.objective_ids.get(request.obj_slot).copied().ok_or(
        DirectError::InvalidObjectiveSlot {
            slot: request.obj_slot,
            available: lowered.objective_ids.len(),
        },
    )?;
    if request.obj_slot > 0 {
        let _ = sess.activate(obj_id);
    }

    let simplex_bound = map_bound_eval_mode(request.bound_mode);
    let req = solve::Request::new(
        solve::Budget::new(solve::Pivots::new(request.pivots.get()))
            .with_work(request.work_cap.as_cap()),
    )
    .with_cutoff(request.cutoff)
    .with_bound(simplex_bound);

    solve_session_with_request(&mut sess, req, cancel, lowered, request.bound_mode, clock)
}

pub(crate) struct SessionSolveOptions<'a> {
    pub(crate) bound_mode: policy::BoundEvalMode,
    pub(crate) capture_primal: policy::Switch,
    pub(crate) reduced_cost_capture: verify::ReducedCostCapture<'a>,
}

pub(crate) struct DetailedSessionOutcome {
    pub(crate) outcome: DirectOutcome,
    pub(crate) reduced_costs: Option<verify::RawReducedCostBundle>,
    pub(crate) farkas: Option<cert::Farkas>,
    pub(crate) vertex_confirmation: Option<solve::solution::VertexConfirmation>,
}

pub(crate) fn solve_session_with_request(
    sess: &mut session::Session,
    req: solve::Request,
    cancel: Option<&AtomicBool>,
    lowered: &LoweredModel,
    bound_mode: policy::BoundEvalMode,
    clock: &mut clock::DetClock,
) -> Result<DirectOutcome, DirectError> {
    let detailed = solve_session_detailed(
        sess,
        req,
        cancel,
        lowered,
        SessionSolveOptions {
            bound_mode,
            capture_primal: policy::Switch::On,
            reduced_cost_capture: verify::ReducedCostCapture::Off,
        },
        clock,
    )?;

    Ok(detailed.outcome)
}

pub(crate) fn solve_session_detailed(
    sess: &mut session::Session,
    req: solve::Request,
    cancel: Option<&AtomicBool>,
    lowered: &LoweredModel,
    options: SessionSolveOptions<'_>,
    clock: &mut clock::DetClock,
) -> Result<DetailedSessionOutcome, DirectError> {
    enum RawSolved {
        Optimal {
            objective_approx: f64,
            verified: Box<verify::VerifiedBounds>,
            primal: Vec<f64>,
            reduced_costs: Option<verify::RawReducedCostBundle>,
            vertex_confirmation: solve::solution::VertexConfirmation,
        },
        Infeasible(cert::Farkas),
        Cutoff(bound::Safe),
        Unsolved(solve::Unsolved),
    }

    let raw = {
        let outcome = sess.solve_with_clock(req, cancel, clock)?;
        match outcome {
            solve::Outcome::Optimal(view) => {
                let vertex_confirmation = view.vertex_confirmation();
                let objective_approx = view.objective();
                let verified = Box::new(verify::extract_safe_bounds(
                    &view,
                    options.bound_mode,
                    clock,
                )?);
                let reduced_costs = match options.reduced_cost_capture {
                    verify::ReducedCostCapture::Off => None,
                    verify::ReducedCostCapture::All => verify::extract_safe_reduced_costs_filtered(
                        &view,
                        &lowered.col_map,
                        &lowered.col_integrality,
                        options.bound_mode,
                        None,
                        clock,
                    )?,
                    verify::ReducedCostCapture::FixingCutoff(cutoff) => {
                        verify::extract_safe_reduced_costs_filtered(
                            &view,
                            &lowered.col_map,
                            &lowered.col_integrality,
                            options.bound_mode,
                            Some(cutoff),
                            clock,
                        )?
                    }
                };
                let primal = if options.capture_primal.is_on() {
                    let mut primal = Vec::with_capacity(lowered.col_map.len());
                    for &sid in &lowered.col_map {
                        primal.push(view.value(sid).unwrap_or(0.0));
                    }
                    // One unscaled read per mapped column.
                    if !primal.is_empty() {
                        clock.record(
                            clock::CounterFamily::Scan,
                            u64::try_from(primal.len()).unwrap_or(u64::MAX),
                        );
                    }
                    primal
                } else {
                    Vec::new()
                };
                RawSolved::Optimal {
                    objective_approx,
                    verified,
                    primal,
                    reduced_costs,
                    vertex_confirmation,
                }
            }
            solve::Outcome::Infeasible(farkas) => RawSolved::Infeasible(farkas),
            solve::Outcome::Cutoff(safe_bound) => RawSolved::Cutoff(safe_bound),
            solve::Outcome::Unsolved(unsolved) => RawSolved::Unsolved(unsolved),
            _ => return Err(DirectError::UnexpectedOutcome),
        }
    };

    match raw {
        RawSolved::Optimal {
            objective_approx,
            verified,
            primal,
            reduced_costs,
            vertex_confirmation,
        } => {
            let safe_bound = verified.safe_bound;
            let primal_dual_verified = match verified.primal_dual {
                Some(ref cert) => {
                    verify::verify_primal_dual(sess, cert, clock)?;
                    true
                }
                None => false,
            };

            Ok(DetailedSessionOutcome {
                outcome: DirectOutcome::Optimal {
                    objective_approx,
                    safe_bound,
                    primal_dual_verified,
                    primal,
                },
                reduced_costs,
                farkas: None,
                vertex_confirmation: Some(vertex_confirmation),
            })
        }
        RawSolved::Infeasible(farkas) => {
            let margin = farkas.margin();
            let verified = verify::verify_farkas(sess, &farkas, clock)?;

            Ok(DetailedSessionOutcome {
                outcome: DirectOutcome::Infeasible { verified, margin },
                reduced_costs: None,
                farkas: verified.then_some(farkas),
                vertex_confirmation: None,
            })
        }
        RawSolved::Cutoff(safe_bound) => Ok(DetailedSessionOutcome {
            outcome: DirectOutcome::Cutoff { safe_bound },
            reduced_costs: None,
            farkas: None,
            vertex_confirmation: None,
        }),
        RawSolved::Unsolved(unsolved) => Ok(DetailedSessionOutcome {
            outcome: DirectOutcome::Unsolved {
                cause: unsolved.cause,
                bound: unsolved.bound,
            },
            reduced_costs: None,
            farkas: None,
            vertex_confirmation: None,
        }),
    }
}

/// Maps a [`policy::BoundEvalMode`] to the corresponding simplex [`solve::Bound`] policy.
pub fn map_bound_eval_mode(mode: policy::BoundEvalMode) -> solve::Bound {
    match mode {
        policy::BoundEvalMode::Each => solve::Bound::Each,
        policy::BoundEvalMode::Direct => solve::Bound::Direct,
        policy::BoundEvalMode::Asked => solve::Bound::Asked,
        policy::BoundEvalMode::SteeringOnly => solve::Bound::SteeringOnly,
    }
}

fn side_role(ep: domain::Endpoint) -> simplex_model::column::SideRole {
    match ep {
        domain::Endpoint::Finite(_) => simplex_model::column::SideRole::Owned,
        domain::Endpoint::Free => simplex_model::column::SideRole::Steering,
    }
}

/// Solves a leaf LP relaxation inside a [`clock::DummyClockGuard`] returning exact Farkas rays,
/// safe dual multipliers, or basis partition state without exposing `milp_simplex` types.
pub fn solve_leaf_lp(
    request: &LeafSolveRequest<'_>,
    clock: &mut clock::DetClock,
) -> Result<LeafSolveOutcome, DirectError> {
    let km = request.model;
    let lowered = request.lowered;
    let obj_slot = km
        .levels()
        .iter()
        .position(|lvl| lvl.id == request.active_level)
        .ok_or(DirectError::InvalidObjectiveSlot {
            slot: 0,
            available: lowered.objective_ids.len(),
        })?;

    let mut row_to_cid: BTreeMap<simplex_model::row::Id, problem::constraint::Id> = BTreeMap::new();
    for (slot, spec) in km.linear_rows().iter().enumerate() {
        if let Some(Some(rid)) = lowered.linear_row_map.get(slot) {
            row_to_cid.insert(*rid, spec.id);
        }
    }
    for (slot, spec) in km.cardinalities().iter().enumerate() {
        if let Some(Some(rid)) = lowered.card_row_map.get(slot) {
            row_to_cid.insert(*rid, spec.id);
        }
    }

    let mut dummy = clock.enter_dummy();
    let mut sess = session::Session::new(
        Arc::clone(&lowered.simplex_model),
        request.lp_policy.to_simplex_policy(),
    );
    if obj_slot > 0
        && let Some(&oid) = lowered.objective_ids.get(obj_slot)
    {
        let _ = sess.activate(oid);
    }
    if let Some(warm) = request.warm_state {
        let _ = sess.load(&warm.snapshot);
    }
    for &(col, side, val) in request.tightenings {
        if let Some(&sid) = lowered.col_map.get(col.slot()) {
            let _ = sess
                .tighten(sid, side, val)
                .map_err(|_| DirectError::UnexpectedOutcome)?;
        }
    }

    let simplex_req = solve::Request::new(
        solve::Budget::new(solve::Pivots::new(request.lp_policy.max_node_pivots.get()))
            .with_work(request.lp_policy.node_work_cap.as_cap()),
    )
    .with_bound(solve::Bound::Each);

    enum RawLeaf {
        Infeasible(Vec<(problem::constraint::Id, number::Rational)>),
        Optimal(Option<Vec<(problem::constraint::Id, number::Rational)>>),
        NonCertifiable(&'static str),
    }

    let raw = {
        let outcome = sess.solve_with_clock(simplex_req, None, dummy.clock_mut())?;
        match outcome {
            solve::Outcome::Infeasible(farkas) => RawLeaf::Infeasible(
                multipliers_to_constraint_rationals(farkas.multipliers(), &row_to_cid)?,
            ),
            solve::Outcome::Optimal(view) => {
                let duals = match view.safe_multipliers() {
                    Ok(Some((_, slice))) => {
                        Some(multipliers_to_constraint_rationals(slice, &row_to_cid)?)
                    }
                    Ok(None) => None,
                    Err(_) => {
                        let _ = dummy.finish();
                        return Ok(LeafSolveOutcome::NonCertifiable("safe_multipliers error"));
                    }
                };
                RawLeaf::Optimal(duals)
            }
            solve::Outcome::Cutoff(_) => RawLeaf::NonCertifiable("unexpected cutoff without bound"),
            solve::Outcome::Unsolved(_) => {
                RawLeaf::NonCertifiable("lp relaxation did not reach optimality or infeasibility")
            }
            _ => RawLeaf::NonCertifiable("unsupported simplex outcome"),
        }
    };
    let _ = dummy.finish();

    match raw {
        RawLeaf::Infeasible(mults) => Ok(LeafSolveOutcome::Infeasible(mults)),
        RawLeaf::Optimal(duals) => {
            let snap = sess.basis(simplex_snapshot::Weights::Drop);
            Ok(LeafSolveOutcome::Optimal {
                duals,
                basis_state: Box::new(basis::BasisState::from_snapshot_only(snap)),
            })
        }
        RawLeaf::NonCertifiable(reason) => Ok(LeafSolveOutcome::NonCertifiable(reason)),
    }
}

fn multipliers_to_constraint_rationals(
    mults: &[(simplex_model::row::Id, bound::Multiplier)],
    row_to_cid: &BTreeMap<simplex_model::row::Id, problem::constraint::Id>,
) -> Result<Vec<(problem::constraint::Id, number::Rational)>, DirectError> {
    let mut out = Vec::with_capacity(mults.len());
    for &(rid, mult) in mults {
        let Some(&cid) = row_to_cid.get(&rid) else {
            return Err(DirectError::UnknownRowReference);
        };
        out.push((cid, multiplier_to_rational(mult)?));
    }

    Ok(out)
}

fn multiplier_to_rational(mult: bound::Multiplier) -> Result<number::Rational, DirectError> {
    let num = BigInt::from(mult.numerator());
    let exp = mult.exponent();
    let rational = if exp >= 0 {
        let shift = usize::try_from(exp).map_err(|_| DirectError::MultiplierExponentOverflow)?;
        if shift > 1024 {
            return Err(DirectError::MultiplierExponentOverflow);
        }
        let den = BigInt::from(1_u8) << shift;
        BigRational::new(num, den)
    } else {
        let shift = usize::try_from(-i32::from(exp))
            .map_err(|_| DirectError::MultiplierExponentOverflow)?;
        if shift > 1024 {
            return Err(DirectError::MultiplierExponentOverflow);
        }
        let scale = BigInt::from(1_u8) << shift;
        BigRational::from_integer(num * scale)
    };

    Ok(number::Rational::from_big(rational))
}

fn terms_to_simplex(
    terms: &[model::CsrTerm],
    col_map: &[simplex_model::column::Id],
) -> Result<simplex_model::term::Terms, DirectError> {
    let pairs = terms.iter().filter(|t| t.coeff != 0).filter_map(|t| {
        col_map
            .get(t.column.slot())
            .copied()
            .map(|sid| (sid, t.coeff))
    });
    let out = simplex_model::term::Terms::from_values(pairs)?;

    Ok(out)
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};

    use crate::lp_bridge::direct;
    use crate::policy;

    #[test]
    fn direct_lowering_and_solve_finds_exact_lp_optimum() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(4),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 2), (x1, 5)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lowered = direct::lower_problem(&prob).unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = direct::DirectRequest::from_policy(&lp_pol)
            .with_budget(
                policy::PositiveCount::const_new(500),
                policy::DetBudget::from_ticks(256),
            )
            .with_bound_mode(policy::BoundEvalMode::Direct);
        let out = direct::solve_direct(&lowered, &lp_pol, req, None, &mut clk).unwrap();

        match out {
            direct::DirectOutcome::Optimal {
                safe_bound, primal, ..
            } => {
                // min 2*x0 + 5*x1 s.t. x0 + x1 >= 4 -> x0=4, x1=0, obj=8
                assert_eq!(safe_bound.unwrap().value().floor(), Some(8));
                assert!((primal.first().copied().unwrap_or(0.0) - 4.0).abs() <= (1.0 / 65_536.0));
            }
            other => panic!("expected Optimal direct LP, got {other:?}"),
        }
    }
}
