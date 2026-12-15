//! Basis primal, dual, and residual recomputation helpers shared across engines.
//!
//! Recomputes `x_B`, `y`, `d`, iterative primal refinement, and compensated residual checks from a
//! factored basis [`super::inverse::Inverse`], charging every structural scan to
//! [`crate::counter::Counters`].

use crate::basis::{self, inverse, maintenance};
use crate::factor::route;
use crate::index::Key as _;
use crate::sparse::scattered;
use crate::state::{self, partition};
use crate::{counter, policy, scale, session, slot};

/// Neumaier pairwise-compensated accumulation step so wide `±2^53` nonbasic terms never mask small
/// unit-scale entries on the same row.
#[inline]
pub(crate) fn neumaier_add(sum: &mut f64, comp: &mut f64, term: f64) {
    let next = *sum + term;
    let delta = if sum.abs() >= term.abs() {
        (*sum - next) + term
    } else {
        (term - next) + *sum
    };
    *comp += delta;
    *sum = next;
}

/// Nonbasic settlement mode during `Recompute::primal`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SettleKind {
    Standard,
    PreserveFree,
}

/// Recomputes `x`, `y` and `d` from scratch on the factored basis and measures how far the result
/// is from solving the system it claims to. Every check folds with a comparison that a NaN fails,
/// so a non-finite value anywhere fails the check instead of slipping past it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Recompute {
    rows: scattered::Scattered<slot::Row>,
    comp: Vec<f64>,
    positions: scattered::Scattered<slot::Position>,
    solved: scattered::Scattered<slot::Position>,
    duals: scattered::Scattered<slot::Row>,
    passed: counter::Pass,
}

impl Recompute {
    pub(crate) fn new(rows: u32) -> Recompute {
        Recompute {
            rows: scattered::Scattered::new(rows),
            comp: Vec::new(),
            positions: scattered::Scattered::new(rows),
            solved: scattered::Scattered::new(rows),
            duals: scattered::Scattered::new(rows),
            passed: counter::Pass::NONE,
        }
    }

    /// Room for the scaling's rows; the passes counted so far stay.
    pub(crate) fn grow(&mut self, rows: u32) {
        *self = Recompute {
            passed: self.passed,
            ..Recompute::new(rows)
        };
    }

    pub(crate) fn take_passed(&mut self) -> u64 {
        std::mem::take(&mut self.passed).count()
    }

    /// Whatever `recomputes` does is left out of the passes counted, so that a check debug builds
    /// add does not change the work they count.
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn unobserved<T>(&mut self, recomputes: impl FnOnce(&mut Recompute) -> T) -> T {
        let passed = self.passed;

        let result = recomputes(self);
        self.passed = passed;
        result
    }

    /// Restores altered working costs back to true costs on a carried iterate without a full BTRAN
    /// or matrix pass whenever no basic cost was altered: `y` stays bit-for-bit identical,
    /// untouched nonbasics keep their reduced costs, and each altered nonbasic recomputes
    /// `d_j = c_j - a_j^T y` directly from `y` and flips if wrong-signed. Falls back to a full
    /// reprice whenever any altered variable is basic or any recomputed reduced cost is not finite,
    /// charging every inspected entry.
    pub(crate) fn restore_carried(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        tolerance: f64,
    ) -> Result<basis::Restored, session::InvariantError> {
        let missing = session::InvariantError {
            at: "restoration::apply",
        };
        let count = state.costs().altered_count();
        let mut touched: u64 = 0;
        for slot in 0..count {
            let var = state.costs().altered_at(slot).ok_or(missing)?;
            touched = touched.saturating_add(1);
            if state.partition().is_basic(var)? {
                self.charge(counter::Pass::over(touched));
                return Ok(basis::Restored::Fallback);
            }
        }

        for slot in 0..count {
            let var = state.costs().altered_at(slot).ok_or(missing)?;
            let (dot, entries) = scaling.dot_counted(var, state.price().y())?;
            touched = touched.saturating_add(entries);
            let d = state.costs().base(var)? - dot;
            if !d.is_finite() {
                self.charge(counter::Pass::over(touched));
                return Ok(basis::Restored::Fallback);
            }
            state.set_reduced(var, d)?;
        }

        self.charge(counter::Pass::over(touched));
        for slot in 0..count {
            let var = state.costs().altered_at(slot).ok_or(missing)?;
            let _ = state.placement().flip_if_infeasible(var, tolerance)?;
        }
        state.restore_costs();
        Ok(basis::Restored::Carried)
    }

    /// `x_B = B⁻¹(−N x_N)`, with every nonbasic first moved onto the bound its status names.
    pub(crate) fn primal(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<(), session::InvariantError> {
        self.primal_with_settle(inverse, scaling, state, SettleKind::Standard, None)
    }

    /// `x_B = B⁻¹(−N x_N)` keeping doubly-steered free nonbasics at interior `0.0` (for primal
    /// simplex).
    pub(crate) fn primal_preserving_free(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<(), session::InvariantError> {
        self.primal_with_settle(inverse, scaling, state, SettleKind::PreserveFree, None)
    }

    /// `x_B = B⁻¹(rhs_shift − N x_N)` preserving doubly-steered free nonbasics and active interior
    /// RHS perturbation offsets across routine refactorizations.
    pub(crate) fn primal_preserving_free_shifted(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        rhs_shift: &[f64],
    ) -> Result<(), session::InvariantError> {
        self.primal_with_settle(
            inverse,
            scaling,
            state,
            SettleKind::PreserveFree,
            Some(rhs_shift),
        )
    }

    fn primal_with_settle(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        settle: SettleKind,
        rhs_shift: Option<&[f64]>,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "recompute::primal",
        };
        match settle {
            SettleKind::Standard => state.placement().settle_nonbasics()?,
            SettleKind::PreserveFree => state.placement().settle_nonbasics_preserving_free()?,
        }
        self.pass_over(scaling, state);

        self.rows.clear();
        self.rows.set_lost();
        let sides = state.partition().side_slice();
        let values = state.primal().values();
        let structurals = scaling.structurals() as usize;
        let rows = scaling.rows() as usize;
        let by_col = scaling.by_column();
        let compensated =
            scaling.width() == scale::Width::Wide || settle == SettleKind::PreserveFree;
        if compensated {
            self.comp.resize(rows, 0.0);
            self.comp.fill(0.0);
        }
        let row_values = self.rows.values_mut();
        if row_values.len() < rows {
            return Err(missing);
        }
        for col in 0..structurals {
            if *sides.get(col).ok_or(missing)? == 0 {
                continue;
            }
            let value = *values.get(col).ok_or(missing)?;
            if value != 0.0 {
                let line = u32::try_from(col).map_err(|_| missing)?;
                let (col_rows, col_vals) = by_col.line_slices(line).ok_or(missing)?;
                let times = -value;
                if compensated {
                    for (&row, &entry) in col_rows.iter().zip(col_vals) {
                        let slot = row.slot();
                        let sum = row_values.get_mut(slot).ok_or(missing)?;
                        let comp = self.comp.get_mut(slot).ok_or(missing)?;
                        neumaier_add(sum, comp, entry * times);
                    }
                } else {
                    for (&row, &entry) in col_rows.iter().zip(col_vals) {
                        *row_values.get_mut(row.slot()).ok_or(missing)? += entry * times;
                    }
                }
            }
        }
        for row in 0..rows {
            let slot = structurals.saturating_add(row);
            if *sides.get(slot).ok_or(missing)? == 0 {
                continue;
            }
            let value = *values.get(slot).ok_or(missing)?;
            if value != 0.0 {
                let term = (-1.0) * (-value);
                if compensated {
                    let sum = row_values.get_mut(row).ok_or(missing)?;
                    let comp = self.comp.get_mut(row).ok_or(missing)?;
                    neumaier_add(sum, comp, term);
                } else {
                    *row_values.get_mut(row).ok_or(missing)? += term;
                }
            }
        }
        if let Some(shifts) = rhs_shift {
            if shifts.len() < rows {
                return Err(missing);
            }
            for (row, &shift) in shifts.iter().take(rows).enumerate() {
                if shift != 0.0 {
                    if compensated {
                        let sum = row_values.get_mut(row).ok_or(missing)?;
                        let comp = self.comp.get_mut(row).ok_or(missing)?;
                        neumaier_add(sum, comp, shift);
                    } else {
                        *row_values.get_mut(row).ok_or(missing)? += shift;
                    }
                }
            }
        }
        if compensated {
            for (sum, comp) in row_values
                .iter_mut()
                .take(rows)
                .zip(self.comp.iter().copied())
            {
                *sum += comp;
            }
        }
        self.rows.tidy();

        inverse.ftran(&self.rows, &mut self.solved, route::Purpose::Primal)?;
        state.load_basics(&self.solved)?;
        state.settle_moved();
        Ok(())
    }

    /// `y = B⁻ᵀc_B` under the working costs and `d` from it.
    pub(crate) fn duals(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerance: f64,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.duals_scoped(
            inverse,
            scaling,
            state,
            tolerance,
            partition::ColumnScope::All,
        )
    }

    /// Restricted variant of [`Recompute::duals`] updating reduced costs only inside `scope`.
    pub(crate) fn duals_scoped(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerance: f64,
        scope: partition::ColumnScope<'_>,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.pass_over_scoped(scaling, state, scope);
        self.positions.clear();
        let mut largest: f64 = 0.0;
        for (position, var) in state.partition().positions() {
            let cost = state.costs().working(var)?;

            largest = Recompute::larger(largest, cost);
            if cost != 0.0 {
                self.positions
                    .add(position, cost, scattered::Mode::Sparse)?;
            }
        }
        self.positions.tidy();
        inverse.btran(&self.positions, &mut self.duals, route::Purpose::Dual)?;

        let residual = state.load_duals_scoped(&self.duals, scaling, scope)?;
        Ok(maintenance::Residual::of(
            residual,
            tolerance * (1.0 + largest),
        ))
    }

    /// `y` and `d` under the working costs, then every nonbasic flipped to the bound its `d_j` selects.
    pub(crate) fn reprice(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<(), session::InvariantError> {
        self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
        self.flip_infeasible(state, tolerances)?;
        Ok(())
    }

    /// `‖[A −I] x‖∞` against the scale of `x` and `A`.
    pub(crate) fn primal_residual(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        let (residual, denom) = self.primal_residual_scaled(scaling, state)?;
        Ok(maintenance::Residual::of(residual, tolerance * denom))
    }

    /// Returns `(‖[A −I] x‖∞, 1 + ‖x‖∞ · ‖A‖∞)` for normalized residual scaling.
    pub(crate) fn primal_residual_scaled(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(f64, f64), session::InvariantError> {
        self.pass_over(scaling, state);
        let largest = self.accumulate_full_residual(scaling, state, 1.0)?;
        let rows = scaling.rows() as usize;
        let residual = self
            .rows
            .values()
            .iter()
            .take(rows)
            .fold(0.0, |residual, &value| Recompute::larger(residual, value));
        self.rows.clear();
        Ok((residual, 1.0 + largest * scaling.largest()))
    }

    /// `‖c_B − Bᵀ y‖∞` against the scale of basic costs `c_B`.
    pub(crate) fn dual_residual(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        let missing = session::InvariantError {
            at: "recompute::dual_residual",
        };
        let rows = scaling.rows() as usize;
        let structurals = scaling.structurals() as usize;
        let by_col = scaling.by_column();
        let y_slice = state.price().y().values();
        if y_slice.len() < rows {
            return Err(missing);
        }

        let mut residual = 0.0_f64;
        let mut largest = 0.0_f64;
        let mut basic_ops = 0_u64;
        for (_, var) in state.partition().positions() {
            let cost = state.costs().working(var)?;
            largest = Recompute::larger(largest, cost);
            let slot = var.slot();
            let dot = if slot < structurals {
                let line = u32::try_from(slot).map_err(|_| missing)?;
                let (col_rows, col_vals) = by_col.line_slices(line).ok_or(missing)?;
                basic_ops = basic_ops.saturating_add(col_rows.len() as u64 + 1);
                dot_col_y(col_rows, col_vals, y_slice, missing)?
            } else {
                basic_ops = basic_ops.saturating_add(1);
                -*y_slice
                    .get(slot.saturating_sub(structurals))
                    .ok_or(missing)?
            };
            residual = Recompute::larger(residual, cost - dot);
        }
        self.charge(counter::Pass::over(basic_ops));
        Ok(maintenance::Residual::of(
            residual,
            tolerance * (1.0 + largest),
        ))
    }

    /// Applies bounded compensated iterative refinement (`r = -([A −I] x)`, `dx_B = B⁻¹ r`,
    /// `x_B += dx_B`) on the current clean factor so extreme-scale or borderline-conditioned
    /// vertices satisfy strict unscaled activity bounds without disturbing [`Recompute::primal`].
    pub(crate) fn refine_primals(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "recompute::refine_primals",
        };
        let rows = scaling.rows();
        let row_count = rows as usize;
        for _ in 0..6 {
            self.pass_over(scaling, state);
            let _largest = self.accumulate_full_residual(scaling, state, -1.0)?;
            let max_res = self
                .rows
                .values()
                .iter()
                .take(row_count)
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            if max_res == 0.0 || !max_res.is_finite() {
                self.rows.clear();
                break;
            }
            let (shift, scale, inv_scale) = residual_power_shift(max_res);
            if shift > 0 {
                let row_values = self.rows.values_mut().get_mut(..row_count).ok_or(missing)?;
                for v in row_values {
                    if *v != 0.0 && v.is_finite() {
                        *v *= scale;
                    }
                }
            }
            self.rows.tidy();
            if self.rows.keys_slice().is_empty() {
                self.rows.clear();
                break;
            }
            inverse.ftran(&self.rows, &mut self.solved, route::Purpose::Primal)?;
            let mut changed = false;
            if self.solved.tracking() == scattered::Index::Lost {
                for slot in 0..rows {
                    let pos = slot::Position::from_slot(slot);
                    let dx = self.solved.value(pos).unwrap_or(0.0) * inv_scale;
                    if dx != 0.0 && dx.is_finite() {
                        let basic = state.partition().basic_at(pos)?;
                        let prev = state.primal().value(basic)?;
                        state.primal_mut().add(basic, dx)?;
                        if state.primal().value(basic)?.to_bits() != prev.to_bits() {
                            changed = true;
                        }
                    }
                }
            } else {
                for &pos in self.solved.keys_slice() {
                    let dx = self.solved.value(pos).unwrap_or(0.0) * inv_scale;
                    if dx != 0.0 && dx.is_finite() {
                        let basic = state.partition().basic_at(pos)?;
                        let prev = state.primal().value(basic)?;
                        state.primal_mut().add(basic, dx)?;
                        if state.primal().value(basic)?.to_bits() != prev.to_bits() {
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                self.rows.clear();
                break;
            }
        }
        self.rows.clear();
        Ok(())
    }

    /// Applies bounded power-of-two scaled iterative refinement (`r_d = c_B - B^T y`,
    /// `dy = B^-T r_d`, `y += dy`) on the current clean factor and refreshes `(y, d)` so
    /// borderline-conditioned bases satisfy dual residual thresholds.
    #[cfg(test)]
    pub(crate) fn refine_duals(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerance: f64,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.refine_duals_scoped(
            inverse,
            scaling,
            state,
            tolerance,
            partition::ColumnScope::All,
        )
    }

    /// Recomputes `x`, iterative refinement `y = B^{-T} c_B`, and reduced costs `d` confined to `scope`.
    pub(crate) fn refine_duals_scoped(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerance: f64,
        scope: partition::ColumnScope<'_>,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        let missing = session::InvariantError {
            at: "recompute::refine_duals",
        };
        let rows = scaling.rows();
        let row_count = rows as usize;
        let structurals = scaling.structurals() as usize;
        let by_col = scaling.by_column();

        for _ in 0..6 {
            self.positions.clear();
            self.positions.set_lost();
            let pos_values = self.positions.values_mut();
            if pos_values.len() < row_count {
                return Err(missing);
            }
            let y_slice = state.price().y().values();
            if y_slice.len() < row_count {
                return Err(missing);
            }

            let mut max_res = 0.0_f64;
            let mut basic_ops = 0_u64;
            for (position, var) in state.partition().positions() {
                let cost = state.costs().working(var)?;
                let slot = var.slot();
                let dot = if slot < structurals {
                    let line = u32::try_from(slot).map_err(|_| missing)?;
                    let (col_rows, col_vals) = by_col.line_slices(line).ok_or(missing)?;
                    basic_ops = basic_ops.saturating_add(col_rows.len() as u64 + 1);
                    dot_col_y(col_rows, col_vals, y_slice, missing)?
                } else {
                    basic_ops = basic_ops.saturating_add(1);
                    -*y_slice
                        .get(slot.saturating_sub(structurals))
                        .ok_or(missing)?
                };
                let res = cost - dot;
                *pos_values.get_mut(position.slot()).ok_or(missing)? = res;
                max_res = Recompute::larger(max_res, res);
            }
            self.charge(counter::Pass::over(basic_ops));
            if max_res == 0.0 || !max_res.is_finite() {
                self.positions.clear();
                break;
            }
            let (shift, scale, inv_scale) = residual_power_shift(max_res);
            if shift > 0 {
                let pos_values = self
                    .positions
                    .values_mut()
                    .get_mut(..row_count)
                    .ok_or(missing)?;
                for v in pos_values {
                    if *v != 0.0 && v.is_finite() {
                        *v *= scale;
                    }
                }
            }
            self.positions.tidy();
            if self.positions.keys_slice().is_empty() {
                self.positions.clear();
                break;
            }
            inverse.btran(&self.positions, &mut self.duals, route::Purpose::Dual)?;

            let mut changed = false;
            if self.duals.tracking() == scattered::Index::Lost {
                for r_slot in 0..rows {
                    let row = slot::Row::from_slot(r_slot);
                    let dy = self.duals.value(row).unwrap_or(0.0) * inv_scale;
                    if dy != 0.0 && dy.is_finite() {
                        let prev = state.price().dual(row).ok_or(missing)?;
                        state.add_dual(row, dy)?;
                        if state.price().dual(row).ok_or(missing)?.to_bits() != prev.to_bits() {
                            changed = true;
                        }
                    }
                }
            } else {
                for &row in self.duals.keys_slice() {
                    let dy = self.duals.value(row).unwrap_or(0.0) * inv_scale;
                    if dy != 0.0 && dy.is_finite() {
                        let prev = state.price().dual(row).ok_or(missing)?;
                        state.add_dual(row, dy)?;
                        if state.price().dual(row).ok_or(missing)?.to_bits() != prev.to_bits() {
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                self.positions.clear();
                break;
            }
        }
        self.positions.clear();
        self.pass_over_scoped(scaling, state, scope);
        self.duals.clear();
        self.duals.set_lost();
        let dual_vals = self
            .duals
            .values_mut()
            .get_mut(..row_count)
            .ok_or(missing)?;
        let src_y = state.price().y().values().get(..row_count).ok_or(missing)?;
        dual_vals.copy_from_slice(src_y);
        let (residual, max_abs_dot) =
            state.load_duals_compensated_scoped(&self.duals, scaling, scope)?;
        self.duals.clear();
        let mut largest = 0.0_f64;
        for (_, var) in state.partition().positions() {
            largest = Recompute::larger(largest, state.costs().working(var)?);
        }
        let limit = tolerance * (1.0 + largest) + (256.0 * f64::EPSILON) * max_abs_dot;
        Ok(maintenance::Residual::of(residual, limit))
    }

    fn accumulate_full_residual(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        sign: f64,
    ) -> Result<f64, session::InvariantError> {
        let missing = session::InvariantError {
            at: "recompute::primal_residual",
        };
        self.rows.clear();
        self.rows.set_lost();
        let values = state.primal().values();
        let structurals = scaling.structurals() as usize;
        let rows = scaling.rows() as usize;
        let by_col = scaling.by_column();
        let compensated = scaling.width() == scale::Width::Wide || sign < 0.0;
        if compensated {
            self.comp.resize(rows, 0.0);
            self.comp.fill(0.0);
        }
        let row_values = self.rows.values_mut();
        if row_values.len() < rows {
            return Err(missing);
        }
        let mut largest: f64 = 0.0;
        for col in 0..structurals {
            let value = *values.get(col).ok_or(missing)?;
            largest = Recompute::larger(largest, value);
            if value != 0.0 {
                let line = u32::try_from(col).map_err(|_| missing)?;
                let (col_rows, col_vals) = by_col.line_slices(line).ok_or(missing)?;
                if compensated {
                    for (&row, &entry) in col_rows.iter().zip(col_vals) {
                        let slot = row.slot();
                        let sum = row_values.get_mut(slot).ok_or(missing)?;
                        let comp = self.comp.get_mut(slot).ok_or(missing)?;
                        neumaier_add(sum, comp, sign * entry * value);
                    }
                } else {
                    for (&row, &entry) in col_rows.iter().zip(col_vals) {
                        *row_values.get_mut(row.slot()).ok_or(missing)? += entry * value;
                    }
                }
            }
        }
        for row in 0..rows {
            let value = *values.get(structurals.saturating_add(row)).ok_or(missing)?;
            largest = Recompute::larger(largest, value);
            if value != 0.0 {
                if compensated {
                    let sum = row_values.get_mut(row).ok_or(missing)?;
                    let comp = self.comp.get_mut(row).ok_or(missing)?;
                    neumaier_add(sum, comp, -sign * value);
                } else {
                    *row_values.get_mut(row).ok_or(missing)? += -value;
                }
            }
        }
        if compensated {
            for (sum, comp) in row_values
                .iter_mut()
                .take(rows)
                .zip(self.comp.iter().copied())
            {
                *sum += comp;
            }
        }
        Ok(largest)
    }

    /// Basic-column primal consistency `‖B x_B - rhs‖∞` using the `rhs = -N x_N` held in
    /// `self.rows` by the immediately preceding `recompute::primal`. Falls back to full
    /// `primal_residual` if exceeded.
    fn basic_residual(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        let missing = session::InvariantError {
            at: "recompute::basic_residual",
        };
        self.rows.set_lost();
        let values = state.primal().values();
        let structurals = scaling.structurals() as usize;
        let rows = scaling.rows() as usize;
        let by_col = scaling.by_column();
        let compensated = scaling.width() == scale::Width::Wide;
        if compensated {
            self.comp.resize(rows, 0.0);
            self.comp.fill(0.0);
        }
        let row_values = self.rows.values_mut();
        if row_values.len() < rows {
            return Err(missing);
        }
        let mut largest: f64 = 0.0;
        let mut touched: u64 = 0;
        for &var in state.partition().basic_slice() {
            let slot = var.slot();
            let value = *values.get(slot).ok_or(missing)?;
            largest = Recompute::larger(largest, value);
            if value != 0.0 {
                if slot < structurals {
                    let line = u32::try_from(slot).map_err(|_| missing)?;
                    let (col_rows, col_vals) = by_col.line_slices(line).ok_or(missing)?;
                    touched = touched.saturating_add(col_rows.len() as u64);
                    if compensated {
                        for (&row, &entry) in col_rows.iter().zip(col_vals) {
                            let row_slot = row.slot();
                            let sum = row_values.get_mut(row_slot).ok_or(missing)?;
                            let comp = self.comp.get_mut(row_slot).ok_or(missing)?;
                            neumaier_add(sum, comp, -(entry * value));
                        }
                    } else {
                        for (&row, &entry) in col_rows.iter().zip(col_vals) {
                            *row_values.get_mut(row.slot()).ok_or(missing)? -= entry * value;
                        }
                    }
                } else {
                    let row_slot = slot.saturating_sub(structurals);
                    touched = touched.saturating_add(1);
                    if compensated {
                        let sum = row_values.get_mut(row_slot).ok_or(missing)?;
                        let comp = self.comp.get_mut(row_slot).ok_or(missing)?;
                        neumaier_add(sum, comp, value);
                    } else {
                        *row_values.get_mut(row_slot).ok_or(missing)? += value;
                    }
                }
            }
        }
        if compensated {
            for (sum, comp) in row_values
                .iter_mut()
                .take(rows)
                .zip(self.comp.iter().copied())
            {
                *sum += comp;
            }
        }

        let residual = row_values
            .iter()
            .fold(0.0, |residual, &value| Recompute::larger(residual, value));
        self.rows.clear();
        self.charge(counter::Pass::over(
            u64::from(scaling.rows()).saturating_add(touched),
        ));
        Ok(maintenance::Residual::of(
            residual,
            tolerance * 0.5 * (1.0 + largest * scaling.largest()),
        ))
    }

    /// `x`, `y` and `d` from scratch on a clean routine refactor: checks basic consistency against
    /// the held `rhs = -N x_N` first and falls back to full `[A -I]x` only if needed.
    pub(crate) fn check_routine(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<maintenance::Health, session::InvariantError> {
        self.primal(inverse, scaling, state)?;
        let dual = self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
        if self.flip_infeasible(state, tolerances)? > 0 {
            self.primal(inverse, scaling, state)?;
        }

        let primal = match self.basic_residual(scaling, state, tolerances.acceptance.residual)? {
            maintenance::Residual::Within => maintenance::Residual::Within,
            maintenance::Residual::Beyond => {
                self.primal_residual(scaling, state, tolerances.acceptance.residual)?
            }
        };
        let solve = self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
        Ok(maintenance::Health::of(primal.and(dual), solve))
    }

    /// `x`, `y` and `d` from scratch, flipping what the fresh `d` left dual infeasible.
    pub(crate) fn check(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<maintenance::Health, session::InvariantError> {
        self.check_inner(
            inverse,
            scaling,
            state,
            tolerances,
            maintenance::NonbasicAdjust::FlipDualInfeasible,
            partition::ColumnScope::All,
        )
    }

    /// Recomputes `x`, `y` and `d` from scratch without flipping any nonbasic bound assignment,
    /// confining nonbasic dual checks to `scope` (for primal simplex and working-set sifting).
    pub(crate) fn check_preserving_bounds_scoped(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
        scope: partition::ColumnScope<'_>,
    ) -> Result<maintenance::Health, session::InvariantError> {
        self.check_inner(
            inverse,
            scaling,
            state,
            tolerances,
            maintenance::NonbasicAdjust::Preserve,
            scope,
        )
    }

    fn check_inner(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
        adjust: maintenance::NonbasicAdjust,
        scope: partition::ColumnScope<'_>,
    ) -> Result<maintenance::Health, session::InvariantError> {
        let settle = match adjust {
            maintenance::NonbasicAdjust::FlipDualInfeasible => SettleKind::Standard,
            maintenance::NonbasicAdjust::Preserve => SettleKind::PreserveFree,
        };
        self.primal_with_settle(inverse, scaling, state, settle, None)?;
        let dual = self.duals_scoped(
            inverse,
            scaling,
            state,
            tolerances.acceptance.residual,
            scope,
        )?;
        if adjust == maintenance::NonbasicAdjust::FlipDualInfeasible
            && self.flip_infeasible(state, tolerances)? > 0
        {
            self.primal(inverse, scaling, state)?;
        }

        let primal = self.primal_residual(scaling, state, tolerances.acceptance.residual)?;
        let solve = self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
        Ok(maintenance::Health::of(primal.and(dual), solve))
    }

    /// `y` and `d` from scratch right after a full check verified `x` on this exact factor and true
    /// costs were restored: skips recomputing `x` and its residual when no nonbasic flips, returning
    /// the flip count alongside the health verdict.
    pub(crate) fn check_duals(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<(maintenance::Health, u32), session::InvariantError> {
        let dual = self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
        let flipped = self.flip_infeasible(state, tolerances)?;
        let primal = if flipped > 0 {
            self.primal(inverse, scaling, state)?;
            self.primal_residual(scaling, state, tolerances.acceptance.residual)?
        } else {
            maintenance::Residual::Within
        };
        let solve = self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
        Ok((maintenance::Health::of(primal.and(dual), solve), flipped))
    }

    /// Solves for the sum of at most `SOLVE_ERROR_COLUMNS` basic columns spread evenly over the
    /// positions, whose exact solution is one at their positions and zero elsewhere, and measures
    /// how far the factor misses it. A factor that passed and has taken no update since is not tested
    /// again.
    pub(crate) fn solve_error(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        if inverse.tested() {
            return Ok(maintenance::Residual::Within);
        }
        let missing = session::InvariantError {
            at: "recompute::solve_error",
        };
        let rows = state.partition().rows();
        let stride = rows.div_ceil(policy::SOLVE_ERROR_COLUMNS).max(1) as usize;

        self.rows.clear();
        for (_, var) in state.partition().positions().step_by(stride) {
            scaling.add_column(var, 1.0, &mut self.rows)?;
        }
        self.rows.tidy();
        inverse.ftran(&self.rows, &mut self.solved, route::Purpose::Primal)?;
        self.charge(counter::Pass::over(self.rows.count() as u64));
        self.rows.clear();

        let mut error: f64 = 0.0;
        for (position, value) in self.solved.entries() {
            let expected = if position.slot() % stride == 0 {
                1.0
            } else {
                0.0
            };
            error = Recompute::larger(error, value - expected);
        }
        for (position, _) in state.partition().positions().step_by(stride) {
            let value = self.solved.value(position).ok_or(missing)?;
            error = Recompute::larger(error, value - 1.0);
        }

        let residual = maintenance::Residual::of(error, tolerance);
        if residual == maintenance::Residual::Within {
            inverse.pass_test();
        }
        Ok(residual)
    }

    /// `max(largest, |value|)`, except that a NaN wins: `f64::max` would drop it.
    pub(crate) fn larger(largest: f64, value: f64) -> f64 {
        let magnitude = value.abs();

        if magnitude.is_nan() || magnitude > largest {
            magnitude
        } else {
            largest
        }
    }

    fn charge(&mut self, pass: counter::Pass) {
        self.passed = self.passed.plus(pass);
    }

    fn pass_over(&mut self, scaling: &scale::Scaling, state: &state::State) {
        let nonzeros = scaling.by_column().nonzeros() as u64;

        self.charge(counter::Pass::over(
            u64::from(state.partition().vars()).saturating_add(nonzeros),
        ));
    }

    fn pass_over_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        scope: partition::ColumnScope<'_>,
    ) {
        match scope {
            partition::ColumnScope::WorkingSet {
                structurals,
                nonzeros,
                ..
            } => {
                let active_count = u64::try_from(structurals.len()).unwrap_or(u64::MAX);
                let touched = active_count
                    .saturating_add(u64::from(scaling.rows()))
                    .saturating_add(nonzeros);
                self.charge(counter::Pass::over(touched));
            }
            partition::ColumnScope::Mask(_) => {
                let by_col = scaling.by_column();
                let col_count = scaling.structurals();
                let mut active_count = 0_u64;
                let mut active_nnz = 0_u64;
                for col in 0..col_count {
                    let var = slot::Var::from_slot(col);
                    if scope.allows(var, col_count) {
                        active_count = active_count.saturating_add(1);
                        if let Some((col_rows, _)) = by_col.line_slices(col) {
                            active_nnz = active_nnz.saturating_add(col_rows.len() as u64);
                        }
                    }
                }
                let touched = active_count
                    .saturating_add(u64::from(scaling.rows()))
                    .saturating_add(active_nnz);
                self.charge(counter::Pass::over(touched));
            }
            partition::ColumnScope::All => self.pass_over(scaling, state),
        }
    }

    /// Moves every nonbasic the current `d` leaves dual infeasible to the bound its sign selects;
    /// returns how many moved.
    fn flip_infeasible(
        &mut self,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<u32, session::InvariantError> {
        self.flip_infeasible_with_tol(state, tolerances.numerical.feasibility.dual)
    }

    /// Moves every nonbasic whose `d` violates `dual_tolerance`; returns how many moved.
    pub(crate) fn flip_infeasible_with_tol(
        &mut self,
        state: &mut state::State,
        dual_tolerance: f64,
    ) -> Result<u32, session::InvariantError> {
        self.charge(counter::Pass::over(u64::from(state.partition().vars())));

        state.placement().flip_infeasible(dual_tolerance)
    }
}

fn residual_power_shift(max_res: f64) -> (i32, f64, f64) {
    // Power-of-two scaling preserves every mantissa bit while preventing sub-`ZERO` residuals on
    // small-magnitude basic variables from being dropped by `tidy` or sparse `ftran`/`btran`.
    let max_exp = max_res.log2().floor().clamp(-120.0, 20.0) as i32;
    let shift = (10_i32.saturating_sub(max_exp)).clamp(0, 60);
    (shift, 2.0_f64.powi(shift), 2.0_f64.powi(-shift))
}

fn dot_col_y(
    col_rows: &[slot::Row],
    col_vals: &[f64],
    y_slice: &[f64],
    missing: session::InvariantError,
) -> Result<f64, session::InvariantError> {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (&r, &a) in col_rows.iter().zip(col_vals) {
        let yv = *y_slice.get(r.slot()).ok_or(missing)?;
        neumaier_add(&mut sum, &mut comp, a * yv);
    }
    Ok(sum + comp)
}
