//! Piecewise-linear Phase I infeasibility minimization and Farkas certificate assembly for primal simplex.
//!
//! Minimizes the sum of infeasibilities strictly over owned constraint and column bounds while
//! isolating infinite stand-in (`SideRole::Steering`) endpoints from penalty terms, maintains sparse
//! basic infeasibility positions in constant time per update, computes exact Phase I duals
//! `y^I = B^{-T} w_B` via hypersparse BTRAN, and transitions smoothly to Phase II while preserving
//! the current factorization and edge weights.
//!
//! # References
//!
//! - Philip Wolfe (1963). A technique for resolving degeneracy in linear programming. Journal of the Society for Industrial and Applied Mathematics 11(2):205-211.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
//! - John A. J. Hall, Ken I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and how to exploit it. Computational Optimization and Applications 32(3):259-283.

use milp_core::index::{self, Key as _};

use crate::basis;
use crate::factor::route;
use crate::model::{self, column};
use crate::sparse::scattered;
use crate::state::{self, domain, partition};
use crate::{scale, session, slot};

const ABSENT: u32 = u32::MAX;

/// Current optimization phase of the primal simplex solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PhaseMode {
    /// Minimizing the piecewise-linear sum of owned bound violations.
    PhaseI,
    /// Minimizing the active model objective while maintaining primal feasibility.
    PhaseII,
}

/// Owned-bound feasibility classification for one basic basis position in Phase I.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViolateState {
    /// Basic value lies within its owned bounds (modulo feasibility tolerance).
    Feasible,
    /// Basic value lies strictly below an owned lower bound (`w_p = -1`).
    BelowLower,
    /// Basic value lies strictly above an owned upper bound (`w_p = +1`).
    AboveUpper,
}

impl ViolateState {
    #[inline]
    pub(crate) const fn weight(self) -> f64 {
        match self {
            ViolateState::Feasible => 0.0,
            ViolateState::BelowLower => -1.0,
            ViolateState::AboveUpper => 1.0,
        }
    }
}

/// Computes the effective steering roles of `var` over the model's initial boxes and live boxes.
pub(crate) fn effective_steering(
    model: &model::Model,
    domain: &domain::Domain,
    var: slot::Var,
) -> column::Steering {
    match (model.bounds(var), domain.bounds(var)) {
        (Some(built), Ok(now)) => model.steering_of(var).in_force(built, now),
        _ => model.steering_of(var),
    }
}

/// Classifies a single variable's primal feasibility wrt owned bounds under `allowance`.
pub(crate) fn classify_variable(
    model: &model::Model,
    state: &state::State,
    var: slot::Var,
    allowance: domain::Allowance,
) -> Result<ViolateState, session::InvariantError> {
    if state.rows().saved(var).is_some() {
        return Ok(ViolateState::Feasible);
    }
    let value = state.primal().value(var)?;
    let (lower, upper) = state.domain().get(var)?;
    let tol = state.domain().scaled_tolerance(var, allowance)?;
    let steering = effective_steering(model, state.domain(), var);
    if value.is_nan() {
        return Ok(if !steering.lower.is_steering() {
            ViolateState::BelowLower
        } else if !steering.upper.is_steering() {
            ViolateState::AboveUpper
        } else {
            ViolateState::Feasible
        });
    }
    if !steering.lower.is_steering() && value < lower - tol {
        Ok(ViolateState::BelowLower)
    } else if !steering.upper.is_steering() && value > upper + tol {
        Ok(ViolateState::AboveUpper)
    } else {
        Ok(ViolateState::Feasible)
    }
}

/// Tracks Phase I infeasibilities, basic cost vector `w_B`, and sparse hypersparse BTRAN RHS.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PhaseState {
    mode: PhaseMode,
    states: index::Vec<slot::Position, ViolateState>,
    weights: index::Vec<slot::Position, f64>,
    infeasible: Vec<slot::Position>,
    infeasible_pos: index::Vec<slot::Position, u32>,
    w_rhs: scattered::Scattered<slot::Position>,
    dw_rhs: scattered::Scattered<slot::Position>,
    scan_work: u64,
}

/// Context passed when updating Phase I infeasibilities and duals after one step.
pub(crate) struct StepUpdate<'a> {
    pub(crate) model: &'a model::Model,
    pub(crate) scaling: &'a scale::Scaling,
    pub(crate) allowance: domain::Allowance,
    pub(crate) touched: &'a [slot::Position],
    pub(crate) exchanged: Option<(slot::Position, slot::Var, slot::Var, f64, f64)>,
}

impl PhaseState {
    pub(crate) fn new(rows: u32) -> PhaseState {
        let mut states = index::Vec::new();
        states.fill(rows, ViolateState::Feasible);
        let mut weights = index::Vec::new();
        weights.fill(rows, 0.0);
        let mut infeasible_pos = index::Vec::new();
        infeasible_pos.fill(rows, ABSENT);

        PhaseState {
            mode: PhaseMode::PhaseI,
            states,
            weights,
            infeasible: Vec::new(),
            infeasible_pos,
            w_rhs: scattered::Scattered::new(rows),
            dw_rhs: scattered::Scattered::new(rows),
            scan_work: 0,
        }
    }

    pub(crate) fn grow(&mut self, rows: u32) {
        while self.states.count() < rows {
            self.states.push(ViolateState::Feasible);
            self.weights.push(0.0);
            self.infeasible_pos.push(ABSENT);
        }
        if self.w_rhs.values().len() != rows as usize {
            self.w_rhs = scattered::Scattered::new(rows);
            self.dw_rhs = scattered::Scattered::new(rows);
        }
    }

    pub(crate) fn mode(&self) -> PhaseMode {
        self.mode
    }

    pub(crate) fn set_phase_ii(&mut self) {
        self.mode = PhaseMode::PhaseII;
        self.infeasible.clear();
        self.states.values_mut().fill(ViolateState::Feasible);
        self.weights.values_mut().fill(0.0);
        self.infeasible_pos.values_mut().fill(ABSENT);
        self.w_rhs.clear();
        self.dw_rhs.clear();
    }

    pub(crate) fn weight_at(&self, position: slot::Position) -> f64 {
        self.weights.get(position).copied().unwrap_or(0.0)
    }

    pub(crate) fn state_at(&self, position: slot::Position) -> Option<ViolateState> {
        self.states.get(position).copied()
    }

    pub(crate) fn take_scan_work(&mut self) -> u64 {
        std::mem::take(&mut self.scan_work)
    }

    /// Scans basic positions once to classify Phase I states and build `w_rhs`.
    /// Returns `true` if any basic variable exceeds its owned bounds (`PhaseI`), `false` (`PhaseII`).
    pub(crate) fn rebuild_from_primal(
        &mut self,
        model: &model::Model,
        state: &state::State,
        allowance: domain::Allowance,
    ) -> Result<bool, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"primal_phase::rebuild_from_primal",
        };
        let rows = state.partition().rows();
        self.grow(rows);
        self.infeasible.clear();
        self.infeasible_pos.values_mut().fill(ABSENT);
        self.w_rhs.clear();

        let basic = state.partition().basic_slice();
        for (slot, &var) in basic.iter().enumerate() {
            let pos_slot = u32::try_from(slot).map_err(|_| missing)?;
            let pos = slot::Position::from_slot(pos_slot);
            let vs = classify_variable(model, state, var, allowance)?;
            *self.states.get_mut(pos).ok_or(missing)? = vs;
            let weight = vs.weight();
            *self.weights.get_mut(pos).ok_or(missing)? = weight;
            if weight != 0.0 {
                let idx = u32::try_from(self.infeasible.len()).map_err(|_| missing)?;
                self.infeasible.push(pos);
                *self.infeasible_pos.get_mut(pos).ok_or(missing)? = idx;
                self.w_rhs.add_sparse(pos, weight)?;
            }
        }
        self.w_rhs.tidy();
        self.scan_work = self.scan_work.saturating_add(u64::from(rows));

        let has_infeasible = !self.infeasible.is_empty();
        self.mode = if has_infeasible {
            PhaseMode::PhaseI
        } else {
            PhaseMode::PhaseII
        };
        Ok(has_infeasible)
    }

    /// Computes exact Phase I dual vector `y^I = B^{-T} w_B` and nonbasic reduced costs `d_N^I`
    /// over `scope`.
    pub(crate) fn price_phase1(
        &mut self,
        basis: &mut basis::Basis,
        scaling: &scale::Scaling,
        state: &mut state::State,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<f64, session::InvariantError> {
        if self.infeasible.is_empty() {
            self.mode = PhaseMode::PhaseII;
            return Ok(0.0);
        }
        self.sync_w_rhs()?;
        basis.btran_rhs(&self.w_rhs, route::Purpose::Dual)?;
        let (residual, scan_ops) = state.load_phase1_duals_scoped(
            basis.workspace().rho(),
            scaling,
            self.weights.values(),
            scope,
        )?;
        self.scan_work = self.scan_work.saturating_add(scan_ops);
        Ok(residual)
    }

    /// Updates affected basic `ViolateState` entries after a pivot or bound flip and shifts
    /// `y^I, d_N^I` incrementally via hypersparse `B^{-T} dw_B` within `scope` without rescanning
    /// inactive columns. Returns `true` when zero infeasibilities remain and Phase I completes.
    pub(crate) fn update_after_step(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        update: StepUpdate<'_>,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<bool, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"primal_phase::update_after_step",
        };
        self.dw_rhs.clear();

        if let Some((ex_pos, _, _, _, _)) = update.exchanged {
            // `step_phase1_duals_primal` already shifted `(y, d_N)` to weight `0.0` at `ex_pos`;
            // re-classify the incoming basic variable from `0.0` so any remaining violation enters
            // `dw_rhs` and `infeasible` cleanly.
            let _ = self.set_position_state(ex_pos, ViolateState::Feasible)?;
            let var = state.partition().basic_at(ex_pos)?;
            let vs = classify_variable(update.model, state, var, update.allowance)?;
            if self.set_position_state(ex_pos, vs)? {
                let next_w = *self.weights.get(ex_pos).ok_or(missing)?;
                if next_w != 0.0 {
                    self.dw_rhs.add_sparse(ex_pos, next_w)?;
                }
            }
        }

        for &pos in update.touched {
            if let Some((ex_pos, _, _, _, _)) = update.exchanged
                && pos == ex_pos
            {
                continue;
            }
            let prev_w = *self.weights.get(pos).ok_or(missing)?;
            let var = state.partition().basic_at(pos)?;
            let vs = classify_variable(update.model, state, var, update.allowance)?;
            if self.set_position_state(pos, vs)? {
                let next_w = *self.weights.get(pos).ok_or(missing)?;
                let dw = next_w - prev_w;
                if dw != 0.0 {
                    self.dw_rhs.add_sparse(pos, dw)?;
                }
            }
        }
        self.scan_work = self
            .scan_work
            .saturating_add(update.touched.len() as u64 + u64::from(update.exchanged.is_some()));

        if self.infeasible.is_empty() {
            self.mode = PhaseMode::PhaseII;
            self.dw_rhs.clear();
            return Ok(true);
        }

        self.dw_rhs.tidy();
        if !self.dw_rhs.keys_slice().is_empty() {
            basis.btran_rhs(&self.dw_rhs, route::Purpose::Dual)?;
            basis.price_indexed_scoped(update.scaling, state, scope)?;
            let ws = basis.workspace();
            state.shift_duals_primal(ws.rho(), ws.row())?;
            self.dw_rhs.clear();
        }
        Ok(false)
    }

    /// Loads `w_rhs` into `basis.workspace().rho()` via exact hypersparse BTRAN for Farkas certification.
    pub(crate) fn prepare_farkas_ray(
        &mut self,
        basis: &mut basis::Basis,
    ) -> Result<bool, session::InvariantError> {
        if self.infeasible.is_empty() {
            return Ok(false);
        }
        self.sync_w_rhs()?;
        basis.btran_rhs(&self.w_rhs, route::Purpose::Dual)?;
        Ok(true)
    }

    fn set_position_state(
        &mut self,
        position: slot::Position,
        next: ViolateState,
    ) -> Result<bool, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"primal_phase::set_position_state",
        };
        let slot = self.states.get_mut(position).ok_or(missing)?;
        let prev = *slot;
        if prev == next {
            return Ok(false);
        }
        *slot = next;
        let next_w = next.weight();
        *self.weights.get_mut(position).ok_or(missing)? = next_w;

        let idx_slot = *self.infeasible_pos.get(position).ok_or(missing)?;
        if next_w == 0.0 {
            if idx_slot != ABSENT {
                let remove_idx = idx_slot as usize;
                let popped = self.infeasible.pop();
                if let Some(last) = popped
                    && remove_idx < self.infeasible.len()
                {
                    if let Some(target) = self.infeasible.get_mut(remove_idx) {
                        *target = last;
                    }
                    if let Some(last_pos) = self.infeasible_pos.get_mut(last) {
                        *last_pos = idx_slot;
                    }
                }
                if let Some(cleared) = self.infeasible_pos.get_mut(position) {
                    *cleared = ABSENT;
                }
            }
        } else if idx_slot == ABSENT {
            let new_idx = u32::try_from(self.infeasible.len()).map_err(|_| missing)?;
            self.infeasible.push(position);
            *self.infeasible_pos.get_mut(position).ok_or(missing)? = new_idx;
        }
        Ok(true)
    }

    /// The sum of infeasibilities phase one minimizes, with the positions scanned for it.
    pub(super) fn total_infeasibility(
        &self,
        state: &state::State,
    ) -> Result<(f64, u64), session::InvariantError> {
        let mut total = 0.0;
        let mut scanned = 0_u64;
        for &pos in &self.infeasible {
            scanned = scanned.saturating_add(1);
            let violated = self.state_at(pos).ok_or(session::InvariantError {
                at: &"primal_phase::total_infeasibility",
            })?;
            let var = state.partition().basic_at(pos)?;
            let x = state.primal().value(var)?;
            let (lower, upper) = state.domain().get(var)?;
            match violated {
                ViolateState::Feasible => {}
                ViolateState::BelowLower => total += (lower - x).max(0.0),
                ViolateState::AboveUpper => total += (x - upper).max(0.0),
            }
        }
        Ok((total, scanned))
    }

    fn sync_w_rhs(&mut self) -> Result<(), session::InvariantError> {
        self.w_rhs.clear();
        for &pos in &self.infeasible {
            let w = *self.weights.get(pos).ok_or(session::InvariantError {
                at: &"primal_phase::sync_w_rhs",
            })?;
            if w != 0.0 {
                self.w_rhs.add_sparse(pos, w)?;
            }
        }
        self.w_rhs.tidy();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::index::Key as _;

    use crate::model::{builder, column, fixture, row};
    use crate::primal::{acceptance, phase, pricing};
    use crate::state::{domain, partition};
    use crate::{basis, counter, policy, scale, slot, state};

    impl phase::PhaseState {
        pub(crate) fn infeasible_count(&self) -> usize {
            self.infeasible.len()
        }
    }

    #[test]
    fn phase_state_ignores_steered_endpoints_and_updates_sparse_weights() {
        let mut b = builder::Builder::new();
        let x0 = b
            .steered(
                column::Bounds::new(0, 1_000_000_000).unwrap(),
                column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
            )
            .unwrap();
        let x1 = b.column(column::Bounds::new(0, 5).unwrap()).unwrap();
        b.row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtLeast(3))
            .unwrap();
        b.row(fixture::terms([(x1, 1)]), row::Range::AtMost(4))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, 1), (x1, 1)])).unwrap();
        let model = Arc::new(b.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let mut bs = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
        let mut cnt = counter::Counters::default();
        let mut dummy_pricing =
            pricing::Pricing::new(st.partition().vars(), policy::PrimalPricing::Auto);
        let mut adapter =
            acceptance::PricingAdapter::new(&mut dummy_pricing, st.partition().vars());
        assert!(
            bs.refactor(&mut st, &scaling, &mut cnt, &mut adapter, None, None)
                .unwrap()
                .is_some()
        );

        // Row 0 slack s0 has bounds [3, +inf) (upper is Steering); row 1 slack s1 has (-inf, 4].
        // rebuild_from_primal sees s0 = 0 < 3 -> BelowLower, s1 = 0 <= 4 -> Feasible.
        let mut ph = phase::PhaseState::new(scaling.rows());
        let allowance = domain::Allowance::Loose(1e-7);
        assert!(ph.rebuild_from_primal(&model, &st, allowance).unwrap());
        assert_eq!(ph.mode(), phase::PhaseMode::PhaseI);
        assert_eq!(ph.infeasible_count(), 1);
        let pos0 = slot::Position::from_slot(0);
        let pos1 = slot::Position::from_slot(1);
        assert_eq!(ph.state_at(pos0), Some(phase::ViolateState::BelowLower));
        assert_eq!(ph.state_at(pos1), Some(phase::ViolateState::Feasible));

        ph.price_phase1(
            &mut bs,
            &scaling,
            &mut st,
            partition::scope::ColumnScope::All,
        )
        .unwrap();
        let s0_var = st.partition().basic_at(pos0).unwrap();
        let (s0_low, _) = st.domain().get(s0_var).unwrap();
        let expected_gap = (s0_low - st.primal().value(s0_var).unwrap()).max(0.0);
        assert!(expected_gap > 0.0);
        assert!((ph.total_infeasibility(&st).unwrap().0 - expected_gap).abs() < 1e-9);

        // Steered upper side of x0 must be classified Feasible even above surrogate bound.
        let x0_var: slot::Var = x0.into();
        let role = phase::effective_steering(&model, st.domain(), x0_var);
        assert_eq!(role.lower, column::SideRole::Owned);
        assert_eq!(role.upper, column::SideRole::Steering);
        st.primal_mut().set(x0_var, 2_000_000_000.0).unwrap();
        assert_eq!(
            phase::classify_variable(&model, &st, x0_var, allowance).unwrap(),
            phase::ViolateState::Feasible
        );

        // NaN primal values on an owned variable must never slip through as Feasible.
        let x1_var: slot::Var = x1.into();
        st.primal_mut().set(x1_var, f64::NAN).unwrap();
        assert_eq!(
            phase::classify_variable(&model, &st, x1_var, allowance).unwrap(),
            phase::ViolateState::BelowLower
        );

        // `price_phase1` must meter both column scan variables and matrix nonzeros (`vars + nnz`).
        let expected_scan =
            u64::from(st.partition().vars()) + scaling.by_column().nonzeros() as u64;
        assert!(ph.take_scan_work() >= expected_scan);

        // Post-exchange `ex_pos` reclassification must detect when the incoming basic lands
        // beyond its owned bound rather than blindly forcing `Feasible`.
        let s1_var = st.partition().basic_at(pos1).unwrap();
        let (_, s1_up) = st.domain().get(s1_var).unwrap();
        st.primal_mut().set(s1_var, s1_up + 1.0).unwrap();
        assert!(
            !ph.update_after_step(
                &mut bs,
                &mut st,
                phase::StepUpdate {
                    model: &model,
                    scaling: &scaling,
                    allowance,
                    touched: &[],
                    exchanged: Some((pos1, s1_var, x0_var, 0.0, 1.0)),
                },
                partition::scope::ColumnScope::All,
            )
            .unwrap()
        );
        assert_eq!(ph.state_at(pos1), Some(phase::ViolateState::AboveUpper));
    }
}
