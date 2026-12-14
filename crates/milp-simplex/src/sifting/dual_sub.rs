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
use crate::session::basis as session_basis;
use crate::sifting::working_set;
use crate::state;
use crate::{counter, dual, policy, scale, session, slot, solve};

/// Batch size for incremental initial `fixed_activity` scan across `0..structurals`.
const INIT_ACTIVITY_BATCH: u32 = 512;

/// Returns `true` when `model` + `state` satisfy conservative Dual subproblem sifting
/// preconditions: fresh slack basis, no deactivated rows, no structural steering/free bounds, no row
/// with both sides unconstrained, and (when `require_dual_feasible` holds) non-negative dual slack
/// across every nonbasic structural column at its current finite bound.
pub(crate) fn can_start_dual_sub(
    model: &model::Model,
    state: &state::State,
    dual_tol: f64,
    require_dual_feasible: bool,
) -> bool {
    let structurals = model.columns();
    let rows = model.rows();
    if structurals == 0
        || rows == 0
        || state.rows().any()
        || state.costs().altered_count() != 0
        || state.partition().has_structurals(structurals)
    {
        return false;
    }

    let col_steering = model.column_steering().values();
    if col_steering.iter().any(|s| s.any()) {
        return false;
    }
    for r in 0..rows {
        let Some(range) = model.ranges().get(slot::Row::from_slot(r)) else {
            return false;
        };
        if range.steering().lower.is_steering() && range.steering().upper.is_steering() {
            return false;
        }
    }

    let sides = state.partition().side_slice();
    let working = state.costs().working_values();
    for c_slot in 0..structurals {
        let slot = c_slot as usize;
        let var = slot::Var::from_slot(c_slot);
        let Ok(fixed) = state.domain().fixed(var) else {
            return false;
        };
        if fixed {
            continue;
        }
        let side = sides.get(slot).copied().unwrap_or(0);
        if require_dual_feasible && side != 0 {
            let cost = working.get(slot).copied().unwrap_or(0.0);
            if -f64::from(side) * cost > dual_tol {
                return false;
            }
        }
    }
    true
}

/// Incremental initializer computing `fixed_activity = A_{N_off} x_{N_off}^*` in `O(nnz)` chunks.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DualSubInit {
    pub(crate) next_col: u32,
    fixed_activity: Vec<i128>,
    obj_int: Vec<i64>,
}

impl DualSubInit {
    pub(crate) fn new(model: &model::Model, state: &state::State) -> DualSubInit {
        let n = model.columns() as usize;
        let m = model.rows() as usize;
        let mut obj_int = vec![0_i64; n];
        if let Some(entries) = model.objective(state.costs().objective()) {
            for &(var, cost) in entries {
                if let Some(dst) = obj_int.get_mut(var.slot()) {
                    *dst = cost;
                }
            }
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

/// Outcome of one Dual subproblem chunk step.
pub(crate) enum DualSubOutcome {
    /// Deterministic budget expired or cancelled mid-subproblem; resume identically next call.
    Yielded { cancelled: bool },
    /// Current `W_k` subproblem solved to dual & primal optimality; parent `state.price().y()` updated.
    SubOptimal,
    /// Bound-flip explosion, infeasibility, range overflow, or numerical guard triggered fallback.
    FallbackToPrimal,
}

/// Persistent Dual simplex subproblem state over working set `W_k`.
pub(crate) struct DualSub {
    policy: policy::SimplexPolicy,
    fixed_activity: Vec<i128>,
    obj_int: Vec<i64>,
    parent_statuses: Vec<session_basis::Status>,
    active_col_map: Vec<slot::Var>,
    sub_session: Option<Box<session::Session>>,
    cum_pivots: u64,
    cum_flips: u64,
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
            parent_statuses.push(session_basis::Status::from(st));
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
        };
        if !ds.rebuild_submodel(model, state, working_set, clock)? {
            return Ok(None);
        }
        Ok(Some(ds))
    }

    /// Updates `fixed_activity` for removed (`purged`) and added (`admitted`) columns in `O(nnz(delta))`
    /// and constructs the warm-started subproblem for `W_{k+1}`. Returns `false` on integer range
    /// overflow (triggering clean fallback to in-place primal sifting).
    pub(crate) fn advance_round(
        &mut self,
        model: &model::Model,
        state: &state::State,
        working_set: &working_set::WorkingSet,
        (purged, admitted): (&[slot::Var], &[slot::Var]),
        clock: &mut clock::DetClock,
    ) -> Result<bool, session::InvariantError> {
        let missing = session::InvariantError {
            at: "dual_sub::advance_round",
        };
        let sides = state.partition().side_slice();
        let by_col = model.by_column();
        let mut ops = 0_u64;

        for &var in purged {
            let slot = var.slot();
            let side = *sides.get(slot).ok_or(missing)?;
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
            if let Some(st) = self.parent_statuses.get_mut(slot) {
                *st = session_basis::Status::from(state.partition().status(var)?);
            }
        }
        for &var in admitted {
            let slot = var.slot();
            let side = *sides.get(slot).ok_or(missing)?;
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
        self.rebuild_submodel(model, state, working_set, clock)
    }

    fn rebuild_submodel(
        &mut self,
        model: &model::Model,
        state: &state::State,
        working_set: &working_set::WorkingSet,
        clock: &mut clock::DetClock,
    ) -> Result<bool, session::InvariantError> {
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
        let mut ops = u64::try_from(sub_cols.saturating_add(rows)).unwrap_or(u64::MAX);

        let by_col = model.by_column();
        for &var in active {
            let bounds = state.domain().bounds(var)?;
            let Ok(cid) = builder.column(bounds) else {
                return Ok(false);
            };
            col_ids.push(cid);

            let p_status = self
                .parent_statuses
                .get(var.slot())
                .copied()
                .unwrap_or(session_basis::Status::Lower);
            sub_statuses.push(p_status);

            let cost = self.obj_int.get(var.slot()).copied().unwrap_or(0);
            if cost != 0 {
                let Ok(coeff) = term::Coefficient::new(cost) else {
                    return Ok(false);
                };
                obj_terms.push((cid, coeff));
            }

            let col_u32 = u32::try_from(var.slot()).map_err(|_| missing)?;
            let (col_rows, col_vals) = by_col.line_slices(col_u32).ok_or(missing)?;
            ops = ops.saturating_add(col_rows.len() as u64);
            for (&row, &val) in col_rows.iter().zip(col_vals) {
                let Ok(coeff) = term::Coefficient::new(val) else {
                    return Ok(false);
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
                return Ok(false);
            };
            let Ok(terms) = term::Terms::new(entries) else {
                return Ok(false);
            };
            if builder.row(terms, shifted_range).is_err() {
                return Ok(false);
            }
            let log_status = self
                .parent_statuses
                .get(parent_cols.saturating_add(r_idx))
                .copied()
                .unwrap_or(session_basis::Status::Basic);
            sub_statuses.push(log_status);
        }

        let Ok(sub_obj) = term::Terms::new(obj_terms) else {
            return Ok(false);
        };
        let Ok((ready, _)) = builder.objective(sub_obj) else {
            return Ok(false);
        };
        let sub_model = Arc::new(ready.build());
        let snap = session_basis::Snapshot::from_statuses(&sub_model, &sub_statuses)
            .map_err(|_| missing)?;
        let mut sess = session::Session::new(Arc::clone(&sub_model), self.policy);
        if sub_cols > 0 {
            let _ = sess.load(&snap);
        }
        clock.record(clock::CounterFamily::Scan, ops);
        self.sub_session = Some(Box::new(sess));
        Ok(true)
    }

    pub(crate) fn solve_step(
        &mut self,
        parent_model: &model::Model,
        parent_scaling: &scale::Scaling,
        parent_state: &mut state::State,
        cancel: Option<&AtomicBool>,
        counters: &mut counter::Counters,
        clock: &mut clock::DetClock,
    ) -> Result<DualSubOutcome, session::InvariantError> {
        let rows = parent_model.rows();
        let Some(ref mut sess) = self.sub_session else {
            return Ok(DualSubOutcome::FallbackToPrimal);
        };

        let before = sess.counters();
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(u32::MAX)))
            .with_bound(solve::Bound::SteeringOnly);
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

        let flip_cap = u64::from(rows)
            .saturating_mul(4)
            .max(self.cum_pivots.saturating_mul(3))
            .max(512);
        if self.cum_flips > flip_cap {
            self.sub_session = None;
            return Ok(DualSubOutcome::FallbackToPrimal);
        }

        match outcome_tag {
            1_u8 => Ok(DualSubOutcome::Yielded { cancelled: false }),
            2_u8 => Ok(DualSubOutcome::Yielded { cancelled: true }),
            3_u8 => {
                self.capture_sub_solution(parent_model, parent_scaling, parent_state)?;
                self.sub_session = None;
                Ok(DualSubOutcome::SubOptimal)
            }
            _ => {
                self.sub_session = None;
                Ok(DualSubOutcome::FallbackToPrimal)
            }
        }
    }

    fn capture_sub_solution(
        &mut self,
        parent_model: &model::Model,
        parent_scaling: &scale::Scaling,
        parent_state: &mut state::State,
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

        for (sub_idx, &p_var) in self.active_col_map.iter().enumerate() {
            let sub_var = slot::Var::from_slot(u32::try_from(sub_idx).map_err(|_| missing)?);
            let status = session_basis::Status::from(sub_part.status(sub_var)?);
            if let Some(dst) = self.parent_statuses.get_mut(p_var.slot()) {
                *dst = status;
            }
        }
        for r in 0..rows {
            let sub_log = slot::Var::from_slot(
                u32::try_from(sub_cols.saturating_add(r)).map_err(|_| missing)?,
            );
            let status = session_basis::Status::from(sub_part.status(sub_log)?);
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
        Ok(())
    }

    /// Installs the converged Dual subproblem basis into parent `State`, `Basis`, and `Dual`
    /// once full outer confirmation finds zero improving columns across `0..structurals`.
    pub(crate) fn install_optimal_basis(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        basis: &mut crate::basis::Basis,
        state: &mut state::State,
        dual: &mut dual::Dual,
        counters: &mut counter::Counters,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "dual_sub::install_optimal_basis",
        };
        let snap = session_basis::Snapshot::from_statuses(model, &self.parent_statuses)
            .map_err(|_| missing)?;
        let partition = snap.partition(model).map_err(|_| missing)?;
        state.placement().restore(partition)?;
        dual.load(basis, state, scaling, counters, None)?;
        Ok(())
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
