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

/// Element-wise sign convention when accumulating a scaled structural column into `rows`.
#[derive(Clone, Copy)]
enum ColScaleOp {
    AddScaled,
    SubScaled,
}

#[inline]
fn apply_scaled_col(
    rows: &[slot::Row],
    values: &[f64],
    scale: f64,
    op: ColScaleOp,
    row_values: &mut [f64],
) {
    let (row_chunks, row_rem) = rows.as_chunks::<8>();
    let (val_chunks, val_rem) = values.as_chunks::<8>();
    for (rc, vc) in row_chunks.iter().zip(val_chunks) {
        for (&row, &entry) in rc.iter().zip(vc) {
            if let Some(dst) = row_values.get_mut(row.slot()) {
                match op {
                    ColScaleOp::AddScaled => *dst += entry * scale,
                    ColScaleOp::SubScaled => *dst -= entry * scale,
                }
            }
        }
    }
    for (&row, &entry) in row_rem.iter().zip(val_rem) {
        if let Some(dst) = row_values.get_mut(row.slot()) {
            match op {
                ColScaleOp::AddScaled => *dst += entry * scale,
                ColScaleOp::SubScaled => *dst -= entry * scale,
            }
        }
    }
}

/// Recomputes `x`, `y` and `d` from scratch on the factored basis and measures how far the result
/// is from solving the system it claims to. Every check folds with a comparison that a NaN fails,
/// so a non-finite value anywhere fails the check instead of slipping past it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Recompute {
    pub(in crate::basis) rows: scattered::Scattered<slot::Row>,
    comp: Vec<f64>,
    pub(in crate::basis) positions: scattered::Scattered<slot::Position>,
    pub(in crate::basis) solved: scattered::Scattered<slot::Position>,
    pub(in crate::basis) duals: scattered::Scattered<slot::Row>,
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
        let total_vars = structurals.checked_add(rows).ok_or(missing)?;
        let by_col = scaling.by_column();
        let compensated =
            scaling.width() == scale::Width::Wide || settle == SettleKind::PreserveFree;
        if compensated {
            self.comp.resize(rows, 0.0);
            self.comp.fill(0.0);
        }
        let row_values = self.rows.values_mut();
        if row_values.len() < rows || (compensated && self.comp.len() < rows) {
            return Err(missing);
        }
        let (Some(struct_sides), Some(struct_values), Some(log_sides), Some(log_values)) = (
            sides.get(..structurals),
            values.get(..structurals),
            sides.get(structurals..total_vars),
            values.get(structurals..total_vars),
        ) else {
            return Err(missing);
        };
        if let Some(shifts) = rhs_shift
            && shifts.len() < rows
        {
            return Err(missing);
        }
        for (col, (&side, &value)) in (0_u32..).zip(struct_sides.iter().zip(struct_values)) {
            if side == 0 || value == 0.0 {
                continue;
            }
            let (col_rows, col_vals) = by_col.line_slices(col).ok_or(missing)?;
            let times = -value;
            if compensated {
                for (&row, &entry) in col_rows.iter().zip(col_vals) {
                    let slot = row.slot();
                    if let (Some(sum), Some(comp)) =
                        (row_values.get_mut(slot), self.comp.get_mut(slot))
                    {
                        neumaier_add(sum, comp, entry * times);
                    }
                }
            } else {
                apply_scaled_col(col_rows, col_vals, times, ColScaleOp::AddScaled, row_values);
            }
        }
        if compensated {
            for (((&side, &value), sum), comp) in log_sides
                .iter()
                .zip(log_values)
                .zip(row_values.iter_mut())
                .zip(self.comp.iter_mut())
            {
                if side != 0 && value != 0.0 {
                    let term = (-1.0) * (-value);
                    neumaier_add(sum, comp, term);
                }
            }
        } else {
            for ((&side, &value), dst) in
                log_sides.iter().zip(log_values).zip(row_values.iter_mut())
            {
                if side != 0 && value != 0.0 {
                    *dst += (-1.0) * (-value);
                }
            }
        }
        if let Some(shifts) = rhs_shift {
            if compensated {
                for ((&shift, sum), comp) in shifts
                    .iter()
                    .take(rows)
                    .zip(row_values.iter_mut())
                    .zip(self.comp.iter_mut())
                {
                    if shift != 0.0 {
                        neumaier_add(sum, comp, shift);
                    }
                }
            } else {
                for (&shift, dst) in shifts.iter().take(rows).zip(row_values.iter_mut()) {
                    if shift != 0.0 {
                        *dst += shift;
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
        Ok(maintenance::Residual::of(
            residual,
            tolerance * (1.0 + largest * scaling.largest()),
        ))
    }

    pub(in crate::basis) fn accumulate_full_residual(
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
        if row_values.len() < rows || (compensated && self.comp.len() < rows) {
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
                            if let (Some(sum), Some(comp)) =
                                (row_values.get_mut(row_slot), self.comp.get_mut(row_slot))
                            {
                                neumaier_add(sum, comp, -(entry * value));
                            }
                        }
                    } else {
                        apply_scaled_col(
                            col_rows,
                            col_vals,
                            value,
                            ColScaleOp::SubScaled,
                            row_values,
                        );
                    }
                } else {
                    let row_slot = slot.saturating_sub(structurals);
                    touched = touched.saturating_add(1);
                    if compensated {
                        if let (Some(sum), Some(comp)) =
                            (row_values.get_mut(row_slot), self.comp.get_mut(row_slot))
                        {
                            neumaier_add(sum, comp, value);
                        }
                    } else if let Some(dst) = row_values.get_mut(row_slot) {
                        *dst += value;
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

    pub(in crate::basis) fn charge(&mut self, pass: counter::Pass) {
        self.passed = self.passed.plus(pass);
    }

    pub(in crate::basis) fn pass_over(&mut self, scaling: &scale::Scaling, state: &state::State) {
        let nonzeros = scaling.by_column().nonzeros() as u64;

        self.charge(counter::Pass::over(
            u64::from(state.partition().vars()).saturating_add(nonzeros),
        ));
    }

    pub(in crate::basis) fn pass_over_scoped(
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
        self.charge(counter::Pass::over(u64::from(state.partition().vars())));

        state
            .placement()
            .flip_infeasible(tolerances.numerical.feasibility.dual)
    }
}

pub(in crate::basis) fn dot_col_y(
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

#[cfg(test)]
mod tests {
    use super as recompute;
    use crate::basis::{inverse, maintenance};
    use crate::factor::route;
    use crate::index::Key as _;
    use crate::model::{builder, fixture};
    use crate::sparse::scattered;
    use crate::state::{self, partition};
    use crate::{policy, scale, slot};

    fn build_scaled_problem(rows: u32, cols: u32, wide: bool) -> (scale::Scaling, state::State) {
        let mut b = builder::Builder::new();
        let mut vars = Vec::new();
        for c in 0..cols {
            let hi = if wide && c == 0 { 1_i64 << 48 } else { 6 };
            vars.push(b.column(fixture::bounds(0, hi)).unwrap());
        }
        for r in 0..rows {
            let mut terms = Vec::new();
            for (c, &v) in vars.iter().enumerate() {
                let c_u32 = u32::try_from(c).unwrap();
                if (c_u32 + r) % 2 == 0 || c_u32 == r % cols {
                    let coeff = if (c_u32 + r) % 3 == 0 { -2 } else { 3 };
                    terms.push((v, coeff));
                }
            }
            b.row(fixture::terms(terms), fixture::between(-4, 18))
                .unwrap();
        }
        let obj = vars
            .iter()
            .enumerate()
            .map(|(c, &v)| (v, if c % 2 == 0 { 1 } else { -2 }));
        let (b, _) = b.objective(fixture::terms(obj)).unwrap();
        let model = b.build();
        let scaling = scale::Scaling::new(&model);
        let st = state::State::slack(&model, &scaling);
        (scaling, st)
    }

    fn expected_rhs_and_residual(
        scaling: &scale::Scaling,
        st: &state::State,
        compensated: bool,
        rhs_shift: Option<&[f64]>,
    ) -> Vec<f64> {
        let rows = scaling.rows() as usize;
        let structurals = scaling.structurals() as usize;
        let by_col = scaling.by_column();
        let sides = st.partition().side_slice();
        let values = st.primal().values();
        let mut rhs = vec![0.0_f64; rows];
        let mut comp = vec![0.0_f64; rows];

        for col in 0..structurals {
            if *sides.get(col).unwrap() == 0 {
                continue;
            }
            let val = *values.get(col).unwrap();
            if val == 0.0 {
                continue;
            }
            let (col_rows, col_vals) = by_col.line_slices(u32::try_from(col).unwrap()).unwrap();
            let times = -val;
            for (&r, &entry) in col_rows.iter().zip(col_vals) {
                let s = r.slot();
                if compensated {
                    recompute::neumaier_add(
                        rhs.get_mut(s).unwrap(),
                        comp.get_mut(s).unwrap(),
                        entry * times,
                    );
                } else {
                    *rhs.get_mut(s).unwrap() += entry * times;
                }
            }
        }
        for row in 0..rows {
            let slot = structurals + row;
            if *sides.get(slot).unwrap() == 0 {
                continue;
            }
            let val = *values.get(slot).unwrap();
            if val != 0.0 {
                let term = (-1.0) * (-val);
                if compensated {
                    recompute::neumaier_add(
                        rhs.get_mut(row).unwrap(),
                        comp.get_mut(row).unwrap(),
                        term,
                    );
                } else {
                    *rhs.get_mut(row).unwrap() += term;
                }
            }
        }
        if let Some(shifts) = rhs_shift {
            for (row, &shift) in shifts.iter().take(rows).enumerate() {
                if shift != 0.0 {
                    if compensated {
                        recompute::neumaier_add(
                            rhs.get_mut(row).unwrap(),
                            comp.get_mut(row).unwrap(),
                            shift,
                        );
                    } else {
                        *rhs.get_mut(row).unwrap() += shift;
                    }
                }
            }
        }
        if compensated {
            for (sum, c) in rhs.iter_mut().zip(comp.iter().copied()) {
                *sum += c;
            }
        }
        rhs
    }

    #[test]
    fn primal_and_basic_residual_match_scalar_reference_bit_for_bit() {
        for &(rows, cols, wide) in &[
            (1_u32, 3_u32, false),
            (8, 12, false),
            (17, 24, false),
            (17, 24, true),
        ] {
            let (scaling, mut st) = build_scaled_problem(rows, cols, wide);
            let mut inv = inverse::Inverse::new(&scaling, policy::SimplexPolicy::default());
            inv.refactor(&mut st, &scaling, None).unwrap();

            for c in 0..cols.min(rows) / 2 {
                let v = slot::Var::from_slot(c);
                let pos = slot::Position::from_slot(c);
                let side = if c % 2 == 0 {
                    partition::Status::Lower
                } else {
                    partition::Status::Upper
                };
                let mut col_rhs = scattered::Scattered::new(rows);
                scaling.add_column(v, 1.0, &mut col_rhs).unwrap();
                col_rhs.tidy();
                let mut col_tab = scattered::Scattered::new(rows);
                inv.ftran(&col_rhs, &mut col_tab, route::Purpose::Primal)
                    .unwrap();
                if col_tab.value(pos).unwrap_or(0.0).abs() > 1e-3 {
                    st.placement().pivot(pos, v, &col_tab, side).unwrap();
                    inv.refactor(&mut st, &scaling, None).unwrap();
                }
            }
            for c in 0..cols {
                let v = slot::Var::from_slot(c);
                if !st.partition().is_basic(v).unwrap() && c % 2 == 1 {
                    st.placement().rest(v, partition::Status::Upper).unwrap();
                }
            }
            for r in 0..rows {
                let logical = slot::Var::from_slot(cols + r);
                if !st.partition().is_basic(logical).unwrap() {
                    let status = if r % 2 == 0 {
                        partition::Status::Lower
                    } else {
                        partition::Status::Upper
                    };
                    st.placement().rest(logical, status).unwrap();
                }
            }

            let mut recompute = recompute::Recompute::new(rows);
            recompute.primal(&mut inv, &scaling, &mut st).unwrap();
            let primal_work = recompute.take_passed();
            let expected_primal_work =
                u64::from(st.partition().vars()) + scaling.by_column().nonzeros() as u64;
            assert_eq!(primal_work, expected_primal_work);

            let compensated = scaling.width() == scale::Width::Wide;
            let mut ref_res = expected_rhs_and_residual(&scaling, &st, compensated, None);
            let mut ref_rhs = scattered::Scattered::new(rows);
            for (r, &v) in ref_res.iter().enumerate() {
                if v != 0.0 {
                    ref_rhs
                        .add(
                            slot::Row::from_slot(u32::try_from(r).unwrap()),
                            v,
                            scattered::Mode::Dense,
                        )
                        .unwrap();
                }
            }
            ref_rhs.tidy();
            let mut ref_solved = scattered::Scattered::new(rows);
            inv.ftran(&ref_rhs, &mut ref_solved, route::Purpose::Primal)
                .unwrap();
            for (pos, var) in st.partition().positions() {
                assert_eq!(
                    st.primal().value(var).unwrap().to_bits(),
                    ref_solved.value(pos).unwrap().to_bits(),
                    "primal rows={rows}, wide={wide}, pos={}",
                    pos.slot()
                );
            }

            // Check basic_residual against expected residual vector.
            let tol = policy::SimplexPolicy::default().acceptance.residual;
            let verdict = recompute.basic_residual(&scaling, &st, tol).unwrap();
            assert_eq!(verdict, maintenance::Residual::Within);
            let residual_work = recompute.take_passed();

            let mut touched = 0_u64;
            let mut ref_comp = vec![0.0_f64; rows as usize];
            if compensated {
                ref_comp.fill(0.0);
            }
            for &var in st.partition().basic_slice() {
                let slot = var.slot();
                let val = *st.primal().values().get(slot).unwrap();
                if val != 0.0 {
                    if slot < cols as usize {
                        let (col_rows, col_vals) = scaling
                            .by_column()
                            .line_slices(u32::try_from(slot).unwrap())
                            .unwrap();
                        touched += col_rows.len() as u64;
                        for (&r, &entry) in col_rows.iter().zip(col_vals) {
                            if compensated {
                                recompute::neumaier_add(
                                    ref_res.get_mut(r.slot()).unwrap(),
                                    ref_comp.get_mut(r.slot()).unwrap(),
                                    -(entry * val),
                                );
                            } else {
                                *ref_res.get_mut(r.slot()).unwrap() -= entry * val;
                            }
                        }
                    } else {
                        let r = slot - cols as usize;
                        touched += 1;
                        if compensated {
                            recompute::neumaier_add(
                                ref_res.get_mut(r).unwrap(),
                                ref_comp.get_mut(r).unwrap(),
                                val,
                            );
                        } else {
                            *ref_res.get_mut(r).unwrap() += val;
                        }
                    }
                }
            }
            assert_eq!(residual_work, u64::from(rows) + touched);

            // Also test shifted preserve-free primal recompute.
            let shifts: Vec<f64> = (0..rows)
                .map(|r| if r % 3 == 0 { 0.25 } else { 0.0 })
                .collect();
            recompute
                .primal_preserving_free_shifted(&mut inv, &scaling, &mut st, &shifts)
                .unwrap();
            let shifted_rhs = expected_rhs_and_residual(&scaling, &st, true, Some(&shifts));
            let mut shifted_solved = scattered::Scattered::new(rows);
            let mut rhs_scattered = scattered::Scattered::new(rows);
            for (r, &v) in shifted_rhs.iter().enumerate() {
                if v != 0.0 {
                    rhs_scattered
                        .add(
                            slot::Row::from_slot(u32::try_from(r).unwrap()),
                            v,
                            scattered::Mode::Dense,
                        )
                        .unwrap();
                }
            }
            rhs_scattered.tidy();
            inv.ftran(&rhs_scattered, &mut shifted_solved, route::Purpose::Primal)
                .unwrap();
            for (pos, var) in st.partition().positions() {
                assert_eq!(
                    st.primal().value(var).unwrap().to_bits(),
                    shifted_solved.value(pos).unwrap().to_bits(),
                    "rows={rows}, wide={wide}, pos={}",
                    pos.slot()
                );
            }
        }
    }
}
