//! Incremental LP relaxation session bridging search node domain changes,
//! scaled cutting-plane appends, basis snapshots, and verification boundaries.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use num_rational::BigRational;
use thiserror::Error;

use milp_core::{clock, domain, problem};
use milp_exact::value;
use milp_simplex::{bound, counter, model as simplex_model, session as simplex_session, solve};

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DynamicCutScope {
    Global,
    NodeLocal,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DynamicCutRow {
    row: simplex_model::row::Id,
    active: bool,
    scope: DynamicCutScope,
    terms: Vec<(problem::column::Id, i64)>,
    range: domain::Range,
}

/// Stateful incremental dual simplex relaxation session for branch-and-bound nodes.
#[non_exhaustive]
pub struct LpSession {
    lowered: Arc<direct::LoweredModel>,
    simplex: simplex_session::Session,
    policy: policy::LpBridgePolicy,
    dynamic_cuts: Vec<DynamicCutRow>,
    last_reduced_costs: Option<verify::RawReducedCostBundle>,
}

impl LpSession {
    /// Builds an incremental [`LpSession`] from an already lowered LP model.
    #[must_use]
    pub fn from_lowered(
        lowered: Arc<direct::LoweredModel>,
        lp_policy: policy::LpBridgePolicy,
    ) -> Self {
        let simplex = simplex_session::Session::new(
            Arc::clone(&lowered.simplex_model),
            lp_policy.to_simplex_policy(),
        );

        Self {
            lowered,
            simplex,
            policy: lp_policy,
            dynamic_cuts: Vec::new(),
            last_reduced_costs: None,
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

    /// Exact safe reduced costs captured from the latest optimal [`Self::solve`] when requested.
    #[must_use]
    pub fn last_reduced_costs(&self) -> Option<&verify::RawReducedCostBundle> {
        self.last_reduced_costs.as_ref()
    }

    pub(crate) fn take_reduced_costs(&mut self) -> Option<verify::RawReducedCostBundle> {
        self.last_reduced_costs.take()
    }

    /// Executes incremental dual simplex metered onto `clock`, honoring `request.bound_mode`.
    pub fn solve(
        &mut self,
        request: LpRequest,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<LpOutcome, SessionError> {
        let simplex_req = solve::Request::new(
            solve::Budget::new(solve::Pivots::new(request.pivots.get()))
                .with_work(request.work.as_cap()),
        )
        .with_cutoff(request.cutoff)
        .with_bound(direct::map_bound_eval_mode(request.bound_mode));

        let (out, rc_bundle) = direct::solve_session_with_reduced_costs(
            &mut self.simplex,
            simplex_req,
            cancel,
            &self.lowered,
            request.bound_mode,
            request.capture_reduced_costs,
            clock,
        )?;
        self.last_reduced_costs = rc_bundle;

        Ok(match out {
            direct::DirectOutcome::Optimal {
                objective_approx,
                safe_bound,
                primal_dual_verified,
                primal,
            } => LpOutcome::Optimal {
                objective_approx,
                safe_bound,
                primal_dual_verified,
                primal,
            },
            direct::DirectOutcome::Infeasible { verified, margin } => {
                LpOutcome::Infeasible { verified, margin }
            }
            direct::DirectOutcome::Cutoff { safe_bound } => LpOutcome::Cutoff { safe_bound },
            direct::DirectOutcome::Unsolved { cause, bound } => {
                LpOutcome::Unsolved { cause, bound }
            }
        })
    }

    /// Captures a reversible simplex trail mark before pushing node domain changes.
    pub fn mark(&self) -> simplex_session::trail::Mark {
        self.simplex.mark()
    }

    /// Rewinds simplex domain bounds back to `mark`.
    pub fn undo(&mut self, mark: simplex_session::trail::Mark) -> Result<(), SessionError> {
        self.simplex.undo(mark)?;

        Ok(())
    }

    /// Tightens column `col`'s `side` bound to `value` on the active relaxation trail.
    pub fn tighten_column(
        &mut self,
        col: problem::column::Id,
        side: domain::Side,
        value: i64,
    ) -> Result<bound::Tightened, SessionError> {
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
        let rid = self
            .lowered
            .linear_row_map
            .get(row_slot)
            .copied()
            .flatten()
            .ok_or(SessionError::UnknownRow { slot: row_slot })?;
        let tightened = self.simplex.restrict(rid, side, value)?;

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
        self.dynamic_cuts.push(DynamicCutRow {
            row: rid,
            active: true,
            scope,
            terms: terms.to_vec(),
            range,
        });

        Ok(basis::DynamicRowId::from_simplex(rid))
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

    /// Captures the current basis and crossover pricing snapshot.
    #[must_use]
    pub fn capture_basis(&self, keep_weights: policy::Switch) -> basis::BasisState {
        basis::BasisState::capture(&self.simplex, keep_weights)
    }

    /// Loads `state` onto the underlying simplex session.
    pub fn load_basis(&mut self, state: &basis::BasisState) -> Result<(), SessionError> {
        state.apply(&mut self.simplex)?;

        Ok(())
    }

    /// Loads `state` onto the underlying simplex session, adapting basis statuses deterministically
    /// when dynamic cut counts or row lineage differ.
    pub fn load_basis_or_adapt(&mut self, state: &basis::BasisState) -> Result<(), SessionError> {
        basis::apply_or_adapt(state, &self.lowered, &mut self.simplex)?;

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
        let basis_state = self.capture_basis(policy::Switch::On);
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

    /// Deactivates every node-local dynamic cutting plane appended at or after `mark` (preserving
    /// globally valid lazy cuts), compacting inactive dynamic rows once they reach a proportional
    /// fraction of base model rows.
    ///
    /// Unwind any outer `undo(mark)` box marks pushed after row additions first, since compaction
    /// rebuilds the underlying simplex session from lowered problem bounds.
    pub fn deactivate_dynamic_cuts_since(&mut self, mark: usize) -> Result<(), SessionError> {
        let Some(slice) = self.dynamic_cuts.get_mut(mark..) else {
            return Ok(());
        };
        let to_deactivate: Vec<simplex_model::row::Id> = slice
            .iter()
            .filter(|entry| entry.active && entry.scope == DynamicCutScope::NodeLocal)
            .map(|entry| entry.row)
            .collect();
        if !to_deactivate.is_empty() {
            let _ = self
                .simplex
                .deactivate(&to_deactivate)
                .map_err(|_| SessionError::CutRejected)?;
            for entry in slice {
                if entry.scope == DynamicCutScope::NodeLocal {
                    entry.active = false;
                }
            }
        }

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
            let active_obj = self.simplex.active_objective();
            let mut fresh = Self::from_lowered(Arc::clone(&self.lowered), self.policy);
            fresh
                .simplex
                .activate(active_obj)
                .map_err(|_| SessionError::CutRejected)?;
            for entry in &self.dynamic_cuts {
                if entry.active {
                    let _ =
                        fresh.append_scoped_integer_row(&entry.terms, entry.range, entry.scope)?;
                }
            }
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

    use crate::lp_bridge::session;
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
        let cut_basis = lp1.capture_basis(policy::Switch::On);

        // Restoring cut-carrying basis onto base model without cuts (fewer rows) adapts cleanly.
        assert!(lp2.load_basis(&cut_basis).is_err());
        lp2.load_basis_or_adapt(&cut_basis).unwrap();
        assert!(matches!(
            lp2.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        let base_basis = lp2.capture_basis(policy::Switch::On);

        // Restoring base basis onto cut-augmented session adapts cleanly as well.
        lp1.load_basis_or_adapt(&base_basis).unwrap();
        assert!(matches!(
            lp1.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
    }
}
