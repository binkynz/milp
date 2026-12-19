//! Bounded Dual Simplex subproblem sifting helper for initially dual-feasible finite-boxed LPs.
//!
//! Constructs compact `O(|W_k|)` working-set submodels holding excluded nonbasics fixed in `i128`
//! row activity offsets, solves via dual simplex with warm carried basis snapshots, translates
//! exact power-of-two duals back to parent scale, and guards strictly against bound-flip explosion by
//! diverting cleanly to in-place primal sifting whenever flips, infeasibility, or integer range limits
//! trigger.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use milp_core::clock;

use crate::index::Key as _;
use crate::model::{self, builder, column, row, term};
use crate::session::snapshot;
use crate::sifting::working_set;
use crate::state;
use crate::{counter, dual, policy, scale, session, slot, solve};

/// Batch size for incremental initial `fixed_activity` scan across `0..structurals`.
const INIT_ACTIVITY_BATCH: u32 = 512;

/// Seed dual-feasibility policy required to enter Dual subproblem sifting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DualFeasibilitySeed {
    /// Require every nonbasic structural variable at its bound to already be dual feasible.
    RequireFeasible,
    /// Permit dual-infeasible nonbasic columns (fixed at current bounds via bounded Dual BFRT).
    AllowInfeasible,
}

/// Returns `true` when `model` + `state` satisfy conservative Dual subproblem sifting
/// preconditions: fresh slack basis, no deactivated rows, no structural steering/free bounds, no row
/// with both sides unconstrained, and (when `seed == DualFeasibilitySeed::RequireFeasible`)
/// non-negative dual slack across every nonbasic structural column at its current finite bound.
pub(crate) fn can_start_dual_sub(
    model: &model::Model,
    state: &state::State,
    dual_tol: f64,
    seed: DualFeasibilitySeed,
    clock: &mut clock::DetClock,
) -> bool {
    let (eligible, ops) = check_dual_sub_eligibility(model, state, dual_tol, seed);
    if ops > 0 {
        clock.record(clock::CounterFamily::Scan, ops);
    }
    eligible
}

fn check_dual_sub_eligibility(
    model: &model::Model,
    state: &state::State,
    dual_tol: f64,
    seed: DualFeasibilitySeed,
) -> (bool, u64) {
    let structurals = model.columns();
    let rows = model.rows();
    if structurals == 0
        || rows == 0
        || state.rows().any()
        || state.costs().altered_count() != 0
        || state.partition().has_structurals(structurals)
    {
        return (false, 1);
    }

    let mut ops = 0_u64;
    let col_steering = model.column_steering().values();
    let sides = state.partition().side_slice();
    for (slot, s) in col_steering.iter().enumerate() {
        ops = ops.saturating_add(1);
        let is_free = s.lower.is_steering() && s.upper.is_steering();
        let side = sides.get(slot).copied().unwrap_or(1);
        if is_free || (side > 0 && s.lower.is_steering()) || (side < 0 && s.upper.is_steering()) {
            return (false, ops);
        }
    }
    for r in 0..rows {
        ops = ops.saturating_add(1);
        let Some(range) = model.ranges().get(slot::Row::from_slot(r)) else {
            return (false, ops);
        };
        if range.steering().lower.is_steering() && range.steering().upper.is_steering() {
            return (false, ops);
        }
    }

    let sides = state.partition().side_slice();
    let working = state.costs().working_values();
    for c_slot in 0..structurals {
        ops = ops.saturating_add(1);
        let slot = c_slot as usize;
        let var = slot::Var::from_slot(c_slot);
        let Ok(fixed) = state.domain().fixed(var) else {
            return (false, ops);
        };
        if fixed {
            continue;
        }
        let side = sides.get(slot).copied().unwrap_or(0);
        if seed == DualFeasibilitySeed::RequireFeasible && side != 0 {
            let cost = working.get(slot).copied().unwrap_or(0.0);
            if -f64::from(side) * cost > dual_tol {
                return (false, ops);
            }
        }
    }
    (true, ops)
}

/// Incremental initializer computing `fixed_activity = A_{N_off} x_{N_off}^*` in `O(nnz)` chunks.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DualSubInit {
    pub(crate) next_col: u32,
    fixed_activity: Vec<i128>,
    obj_int: Vec<i64>,
}

impl DualSubInit {
    pub(crate) fn new(
        model: &model::Model,
        state: &state::State,
        clock: &mut clock::DetClock,
    ) -> DualSubInit {
        let n = model.columns() as usize;
        let m = model.rows() as usize;
        let mut ops = u64::try_from(n.saturating_add(m)).unwrap_or(u64::MAX);
        let mut obj_int = vec![0_i64; n];
        if let Some(entries) = model.objective(state.costs().objective()) {
            ops = ops.saturating_add(u64::try_from(entries.len()).unwrap_or(u64::MAX));
            for &(var, cost) in entries {
                if let Some(dst) = obj_int.get_mut(var.slot()) {
                    *dst = cost;
                }
            }
        }
        if ops > 0 {
            clock.record(clock::CounterFamily::Scan, ops);
        }
        DualSubInit {
            next_col: 0,
            fixed_activity: vec![0_i128; m],
            obj_int,
        }
    }

    pub(crate) fn step(
        &mut self,
        model: &model::Model,
        state: &state::State,
        working_set: &working_set::WorkingSet,
    ) -> Result<(u64, bool), session::InvariantError> {
        let missing = session::InvariantError {
            at: "dual_sub::init_step",
        };
        let n = working_set.structurals();
        let end = self.next_col.saturating_add(INIT_ACTIVITY_BATCH).min(n);
        let sides = state.partition().side_slice();
        let by_col = model.by_column();
        let mut ops = 0_u64;

        for col in self.next_col..end {
            ops = ops.saturating_add(1);
            let var = slot::Var::from_slot(col);
            if working_set.is_active(var) {
                continue;
            }
            let side = *sides.get(col as usize).ok_or(missing)?;
            let x_val = fixed_int_value(state.domain().bounds(var)?, side);
            if x_val == 0 {
                continue;
            }
            let (rows, coeffs) = by_col.line_slices(col).ok_or(missing)?;
            ops = ops.saturating_add(rows.len() as u64);
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                if let Some(acc) = self.fixed_activity.get_mut(row.slot()) {
                    *acc = acc.saturating_add(i128::from(coeff).saturating_mul(x_val));
                }
            }
        }
        self.next_col = end;
        Ok((ops, self.next_col >= n))
    }
}

/// Cause for yielding mid-subproblem inside Dual subproblem sifting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum YieldReason {
    /// Deterministic work-unit or pivot budget exhausted.
    Budget,
    /// Cooperative cancellation flag triggered.
    Cancelled,
}

/// Outcome of one Dual subproblem chunk step.
pub(crate) enum DualSubOutcome {
    /// Deterministic budget expired or cancelled mid-subproblem; resume identically next call.
    Yielded { reason: YieldReason },
    /// Current `W_k` subproblem solved to dual & primal optimality; parent `state.price().y()` updated.
    SubOptimal,
    /// Bound-flip explosion, infeasibility, range overflow, or numerical guard triggered a bailout
    /// out of Dual subproblem mode.
    BailOut,
}

/// Persistent Dual simplex subproblem state over working set `W_k`.
pub(crate) struct DualSub {
    policy: policy::SimplexPolicy,
    fixed_activity: Vec<i128>,
    obj_int: Vec<i64>,
    parent_statuses: Vec<snapshot::Status>,
    active_col_map: Vec<slot::Var>,
    sub_session: Option<Box<session::Session>>,
    cum_pivots: u64,
    cum_flips: u64,
    primal_pivots: u64,
    has_feasible_primal_basis: bool,
}

impl std::fmt::Debug for DualSub {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DualSub")
            .field("active_len", &self.active_col_map.len())
            .field("cum_pivots", &self.cum_pivots)
            .field("cum_flips", &self.cum_flips)
            .field("has_session", &self.sub_session.is_some())
            .finish()
    }
}

impl PartialEq for DualSub {
    fn eq(&self, other: &Self) -> bool {
        self.active_col_map == other.active_col_map
            && self.parent_statuses == other.parent_statuses
            && self.cum_pivots == other.cum_pivots
            && self.cum_flips == other.cum_flips
            && self.primal_pivots == other.primal_pivots
            && self.has_feasible_primal_basis == other.has_feasible_primal_basis
    }
}

impl Clone for DualSub {
    fn clone(&self) -> Self {
        DualSub {
            policy: self.policy,
            fixed_activity: self.fixed_activity.clone(),
            obj_int: self.obj_int.clone(),
            parent_statuses: self.parent_statuses.clone(),
            active_col_map: self.active_col_map.clone(),
            sub_session: None,
            cum_pivots: self.cum_pivots,
            cum_flips: self.cum_flips,
            primal_pivots: self.primal_pivots,
            has_feasible_primal_basis: self.has_feasible_primal_basis,
        }
    }
}

impl DualSub {
    pub(crate) fn build_initial(
        model: &model::Model,
        state: &state::State,
        settings: &policy::SimplexPolicy,
        working_set: &working_set::WorkingSet,
        init: DualSubInit,
        clock: &mut clock::DetClock,
    ) -> Result<Option<DualSub>, session::InvariantError> {
        let mut sub_policy = *settings;
        sub_policy.method = policy::Method::Dual;
        sub_policy.crash = policy::Crash::Off;
        sub_policy.bound = policy::BoundEvaluationPolicy::SteeringOnly;

        let total_vars = model.columns().saturating_add(model.rows()) as usize;
        let mut parent_statuses = Vec::with_capacity(total_vars);
        for (_, st) in state.partition().statuses() {
            parent_statuses.push(snapshot::Status::from(st));
        }
        if total_vars > 0 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(total_vars).unwrap_or(u64::MAX),
            );
        }

        let mut ds = DualSub {
            policy: sub_policy,
            fixed_activity: init.fixed_activity,
            obj_int: init.obj_int,
            parent_statuses,
            active_col_map: Vec::new(),
            sub_session: None,
            cum_pivots: 0,
            cum_flips: 0,
            primal_pivots: 0,
            has_feasible_primal_basis: false,
        };
        if !ds.rebuild_submodel(model, state, working_set, clock)? {
            return Ok(None);
        }
        Ok(Some(ds))
    }

    pub(crate) fn parent_statuses(&self) -> &[snapshot::Status] {
        &self.parent_statuses
    }

    /// Updates `fixed_activity` for removed (`purged`) and added (`admitted`) columns in `O(nnz(delta))`
    /// and constructs the warm-started subproblem for `W_{k+1}`. Returns `false` on integer range
    /// overflow or snapshot mismatch (triggering clean fallback to in-place primal sifting).
    pub(crate) fn advance_round(
        &mut self,
        model: &model::Model,
        state: &mut state::State,
        working_set: &working_set::WorkingSet,
        (purged, admitted): (&[slot::Var], &[slot::Var]),
        clock: &mut clock::DetClock,
    ) -> Result<bool, session::InvariantError> {
        let missing = session::InvariantError {
            at: "dual_sub::advance_round",
        };
        let by_col = model.by_column();
        let mut ops = 0_u64;

        for &var in purged {
            ops = ops.saturating_add(1);
            let slot = var.slot();
            let p_status = *self.parent_statuses.get(slot).ok_or(missing)?;
            let side = status_side(p_status);
            let x_val = fixed_int_value(state.domain().bounds(var)?, side);
            if x_val != 0 {
                let (rows, coeffs) = by_col
                    .line_slices(u32::try_from(slot).map_err(|_| missing)?)
                    .ok_or(missing)?;
                ops = ops.saturating_add(rows.len() as u64);
                for (&row, &coeff) in rows.iter().zip(coeffs) {
                    if let Some(acc) = self.fixed_activity.get_mut(row.slot()) {
                        *acc = acc.saturating_add(i128::from(coeff).saturating_mul(x_val));
                    }
                }
            }
            if let Some(rest_status) = to_partition_nonbasic(p_status) {
                state.sync_nonbasic_side(var, rest_status)?;
            }
        }
        for &var in admitted {
            ops = ops.saturating_add(1);
            let slot = var.slot();
            let p_status = *self.parent_statuses.get(slot).ok_or(missing)?;
            let side = status_side(p_status);
            let x_val = fixed_int_value(state.domain().bounds(var)?, side);
            if x_val != 0 {
                let (rows, coeffs) = by_col
                    .line_slices(u32::try_from(slot).map_err(|_| missing)?)
                    .ok_or(missing)?;
                ops = ops.saturating_add(rows.len() as u64);
                for (&row, &coeff) in rows.iter().zip(coeffs) {
                    if let Some(acc) = self.fixed_activity.get_mut(row.slot()) {
                        *acc = acc.saturating_sub(i128::from(coeff).saturating_mul(x_val));
                    }
                }
            }
        }
        if ops > 0 {
            clock.record(clock::CounterFamily::Scan, ops);
        }
        if self.has_feasible_primal_basis {
            self.policy.method = policy::Method::Primal;
        }
        self.rebuild_submodel(model, state, working_set, clock)
    }

    fn rebuild_submodel(
        &mut self,
        model: &model::Model,
        state: &state::State,
        working_set: &working_set::WorkingSet,
        clock: &mut clock::DetClock,
    ) -> Result<bool, session::InvariantError> {
        let mut ops = 0_u64;
        let built = self.assemble_submodel(model, state, working_set, &mut ops)?;
        if ops > 0 {
            clock.record(clock::CounterFamily::Scan, ops);
        }
        let Some(sess) = built else {
            return Ok(false);
        };
        self.sub_session = Some(sess);
        Ok(true)
    }

    fn assemble_submodel(
        &mut self,
        model: &model::Model,
        state: &state::State,
        working_set: &working_set::WorkingSet,
        ops: &mut u64,
    ) -> Result<Option<Box<session::Session>>, session::InvariantError> {
        let missing = session::InvariantError {
            at: "dual_sub::rebuild_submodel",
        };
        let active = working_set.active_structurals();
        let sub_cols = active.len();
        let rows = model.rows() as usize;
        self.active_col_map.clear();
        self.active_col_map.extend_from_slice(active);

        let mut builder = builder::Builder::new();
        let mut col_ids = Vec::with_capacity(sub_cols);
        let mut row_entries: Vec<Vec<(column::Id, term::Coefficient)>> = vec![Vec::new(); rows];
        let mut obj_terms: Vec<(column::Id, term::Coefficient)> = Vec::new();
        let mut sub_statuses = Vec::with_capacity(sub_cols.saturating_add(rows));
        *ops = u64::try_from(sub_cols.saturating_add(rows)).unwrap_or(u64::MAX);

        let by_col = model.by_column();
        for &var in active {
            let bounds = state.domain().bounds(var)?;
            let Ok(cid) = builder.column(bounds) else {
                return Ok(None);
            };
            col_ids.push(cid);

            let p_status = self
                .parent_statuses
                .get(var.slot())
                .copied()
                .unwrap_or(snapshot::Status::Lower);
            sub_statuses.push(p_status);

            let cost = self.obj_int.get(var.slot()).copied().unwrap_or(0);
            if cost != 0 {
                let Ok(coeff) = term::Coefficient::new(cost) else {
                    return Ok(None);
                };
                obj_terms.push((cid, coeff));
            }

            let col_u32 = u32::try_from(var.slot()).map_err(|_| missing)?;
            let (col_rows, col_vals) = by_col.line_slices(col_u32).ok_or(missing)?;
            *ops = ops.saturating_add(col_rows.len() as u64);
            for (&row, &val) in col_rows.iter().zip(col_vals) {
                let Ok(coeff) = term::Coefficient::new(val) else {
                    return Ok(None);
                };
                if let Some(target_row) = row_entries.get_mut(row.slot()) {
                    target_row.push((cid, coeff));
                }
            }
        }

        let parent_cols = model.columns() as usize;
        for (r_idx, entries) in row_entries.into_iter().enumerate() {
            let row_slot = slot::Row::from_slot(u32::try_from(r_idx).map_err(|_| missing)?);
            let range = *model.ranges().get(row_slot).ok_or(missing)?;
            let fixed_act = self.fixed_activity.get(r_idx).copied().unwrap_or(0);
            let Some(shifted_range) = shift_range(range, fixed_act) else {
                return Ok(None);
            };
            let Ok(terms) = term::Terms::new(entries) else {
                return Ok(None);
            };
            if builder.row(terms, shifted_range).is_err() {
                return Ok(None);
            }
            let log_status = self
                .parent_statuses
                .get(parent_cols.saturating_add(r_idx))
                .copied()
                .unwrap_or(snapshot::Status::Basic);
            sub_statuses.push(log_status);
        }

        let Ok(sub_obj) = term::Terms::new(obj_terms) else {
            return Ok(None);
        };
        let Ok((ready, _)) = builder.objective(sub_obj) else {
            return Ok(None);
        };
        let sub_model = Arc::new(ready.build());
        let snap =
            snapshot::Snapshot::from_statuses(&sub_model, &sub_statuses).map_err(|_| missing)?;
        let mut sess = session::Session::new(Arc::clone(&sub_model), self.policy);
        if sub_cols > 0 && sess.load(&snap).is_err() {
            return Ok(None);
        }
        Ok(Some(Box::new(sess)))
    }

    pub(crate) fn solve_step(
        &mut self,
        (parent_model, parent_scaling): (&model::Model, &scale::Scaling),
        parent_state: &mut state::State,
        cancel: Option<&AtomicBool>,
        counters: &mut counter::Counters,
        pivots: solve::Pivots,
        clock: &mut clock::DetClock,
    ) -> Result<DualSubOutcome, session::InvariantError> {
        let rows = parent_model.rows();
        let Some(ref mut sess) = self.sub_session else {
            return Ok(DualSubOutcome::BailOut);
        };

        let before = sess.counters();
        let req =
            solve::Request::new(solve::Budget::new(pivots)).with_bound(solve::Bound::SteeringOnly);
        let outcome_tag = match sess.solve_with_clock(req, cancel, clock) {
            Ok(solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                ..
            })) => 1_u8,
            Ok(solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Cancelled,
                ..
            })) => 2_u8,
            Ok(solve::Outcome::Optimal(_)) => 3_u8,
            Ok(_) => 4_u8,
            Err(solve::Error::Invariant(inv)) => return Err(inv),
        };
        let after = sess.counters();
        counters.absorb_sub_progress(&before, &after);
        let d_piv = after.pivots.saturating_sub(before.pivots);
        let d_flips = after.search.flips.saturating_sub(before.search.flips);
        self.cum_pivots = self.cum_pivots.saturating_add(d_piv);
        self.cum_flips = self.cum_flips.saturating_add(d_flips);

        let primal_bail = if self.policy.method == policy::Method::Primal {
            self.primal_pivots = self.primal_pivots.saturating_add(d_piv);
            let primal_cap = u64::from(rows).saturating_mul(2).max(512);
            after.search.deferred_perturbations > 0 || self.primal_pivots > primal_cap
        } else {
            false
        };
        let flip_cap = u64::from(rows)
            .saturating_mul(4)
            .max(self.cum_pivots.saturating_mul(3))
            .max(512);
        if (self.policy.method == policy::Method::Dual && self.cum_flips > flip_cap) || primal_bail
        {
            self.sub_session = None;
            return Ok(DualSubOutcome::BailOut);
        }

        match outcome_tag {
            1_u8 => Ok(DualSubOutcome::Yielded {
                reason: YieldReason::Budget,
            }),
            2_u8 => Ok(DualSubOutcome::Yielded {
                reason: YieldReason::Cancelled,
            }),
            3_u8 => {
                self.capture_sub_solution(parent_model, parent_scaling, parent_state, clock)?;
                self.has_feasible_primal_basis = true;
                self.sub_session = None;
                Ok(DualSubOutcome::SubOptimal)
            }
            _ => {
                self.sub_session = None;
                Ok(DualSubOutcome::BailOut)
            }
        }
    }

    fn capture_sub_solution(
        &mut self,
        parent_model: &model::Model,
        parent_scaling: &scale::Scaling,
        parent_state: &mut state::State,
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "dual_sub::capture_sub_solution",
        };
        let Some(ref sess) = self.sub_session else {
            return Err(missing);
        };
        let sub_state = sess.state();
        let sub_scaling = sess.scaling();
        let sub_part = sub_state.partition();
        let rows = parent_model.rows() as usize;
        let sub_cols = self.active_col_map.len();
        let parent_cols = parent_model.columns() as usize;
        let mut ops =
            u64::try_from(sub_cols.saturating_add(rows.saturating_mul(2))).unwrap_or(u64::MAX);

        for (sub_idx, &p_var) in self.active_col_map.iter().enumerate() {
            let sub_var = slot::Var::from_slot(u32::try_from(sub_idx).map_err(|_| missing)?);
            let status = snapshot::Status::from(sub_part.status(sub_var)?);
            if let Some(dst) = self.parent_statuses.get_mut(p_var.slot()) {
                *dst = status;
            }
        }
        for r in 0..rows {
            let sub_log = slot::Var::from_slot(
                u32::try_from(sub_cols.saturating_add(r)).map_err(|_| missing)?,
            );
            let status = snapshot::Status::from(sub_part.status(sub_log)?);
            if let Some(dst) = self.parent_statuses.get_mut(parent_cols.saturating_add(r)) {
                *dst = status;
            }
        }

        let sub_y = sub_state.price().y().values();
        let mut parent_y = vec![0.0_f64; rows];
        let sub_cost_exp = sub_state.costs().exponent();
        let par_cost_exp = parent_state.costs().exponent();
        for (r, dst) in parent_y.iter_mut().enumerate() {
            let row = slot::Row::from_slot(u32::try_from(r).map_err(|_| missing)?);
            let y_sub_r = *sub_y.get(r).ok_or(missing)?;
            let sub_row_exp = sub_scaling.exponent(row).unwrap_or(0);
            let par_row_exp = parent_scaling.exponent(row).unwrap_or(0);
            let exp_diff = (sub_cost_exp - sub_row_exp) - (par_cost_exp - par_row_exp);
            *dst = y_sub_r * scale::Scaling::power(exp_diff);
        }
        parent_state.copy_duals_from_slice(&parent_y)?;

        let by_col = parent_scaling.by_column();
        for &p_var in &self.active_col_map {
            let col = u32::try_from(p_var.slot()).map_err(|_| missing)?;
            let (col_rows, col_vals) = by_col.line_slices(col).ok_or(missing)?;
            ops = ops.saturating_add(col_rows.len() as u64 + 1);
            let mut dot = 0.0_f64;
            for (&row, &val) in col_rows.iter().zip(col_vals) {
                let y = *parent_y.get(row.slot()).ok_or(missing)?;
                dot += val * y;
            }
            let cost = parent_state.costs().working(p_var)?;
            parent_state.set_reduced(p_var, cost - dot)?;
        }
        if ops > 0 {
            clock.record(clock::CounterFamily::Scan, ops);
        }
        Ok(())
    }

    /// Installs the converged Dual subproblem basis into parent `State`, `Basis`, and `Dual`
    /// once full outer confirmation finds zero improving columns across `0..structurals`.
    pub(crate) fn install_optimal_basis(
        &self,
        (model, scaling): (&model::Model, &scale::Scaling),
        basis: &mut crate::basis::Basis,
        state: &mut state::State,
        dual: &mut dual::Dual,
        counters: &mut counter::Counters,
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "dual_sub::install_optimal_basis",
        };
        let ops = u64::from(state.partition().vars());
        if ops > 0 {
            clock.record(clock::CounterFamily::Scan, ops);
        }
        let snap =
            snapshot::Snapshot::from_statuses(model, &self.parent_statuses).map_err(|_| missing)?;
        let partition = snap.partition(model).map_err(|_| missing)?;
        state.placement().restore(partition)?;
        dual.load(basis, state, scaling, counters, None)?;
        Ok(())
    }
}

#[inline]
fn to_partition_nonbasic(status: snapshot::Status) -> Option<state::partition::Status> {
    match status {
        snapshot::Status::Lower => Some(state::partition::Status::Lower),
        snapshot::Status::Upper => Some(state::partition::Status::Upper),
        snapshot::Status::Basic => None,
    }
}

#[inline]
fn status_side(status: snapshot::Status) -> i8 {
    match status {
        snapshot::Status::Basic => 0,
        snapshot::Status::Lower => 1,
        snapshot::Status::Upper => -1,
    }
}

fn fixed_int_value(bounds: column::Bounds, side: i8) -> i128 {
    if side < 0 {
        i128::from(bounds.upper())
    } else {
        i128::from(bounds.lower())
    }
}

fn shift_range(range: row::Clipped, fixed_activity: i128) -> Option<row::Range> {
    let steering = range.steering();
    match (steering.lower.is_steering(), steering.upper.is_steering()) {
        (false, false) => {
            let low = i64::try_from(i128::from(range.lower()).checked_sub(fixed_activity)?).ok()?;
            let up = i64::try_from(i128::from(range.upper()).checked_sub(fixed_activity)?).ok()?;
            if low.abs() > column::Bounds::LIMIT || up.abs() > column::Bounds::LIMIT || low > up {
                return None;
            }
            if low == up {
                Some(row::Range::Equal(low))
            } else {
                row::Range::between(low, up).ok()
            }
        }
        (false, true) => {
            let low = i64::try_from(i128::from(range.lower()).checked_sub(fixed_activity)?).ok()?;
            if low.abs() > column::Bounds::LIMIT {
                return None;
            }
            Some(row::Range::AtLeast(low))
        }
        (true, false) => {
            let up = i64::try_from(i128::from(range.upper()).checked_sub(fixed_activity)?).ok()?;
            if up.abs() > column::Bounds::LIMIT {
                return None;
            }
            Some(row::Range::AtMost(up))
        }
        (true, true) => None,
    }
}
