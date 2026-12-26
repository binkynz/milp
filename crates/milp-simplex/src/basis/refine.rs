//! Bounded power-of-two scaled iterative refinement for factored basis primals and duals.
//!
//! Refines `x_B` and `(y, d)` using compensated residual sweeps on extreme-scale or borderline
//! bases without altering the baseline [`super::recompute::Recompute::primal`] solve contract.
//!
//! # References
//!
//! - Nicholas J. Higham (2002). *Accuracy and Stability of Numerical Algorithms*. SIAM, Philadelphia.

use milp_core::index::Key as _;

use crate::basis::{inverse, maintenance, recompute};
use crate::factor::route;
use crate::sparse::scattered;
use crate::state::{self, partition};
use crate::{counter, policy, scale, session, slot};

impl recompute::Recompute {
    /// Refines the `x`, `y` and `d` a full check just found beyond their residual limits on the
    /// strictest factor, and checks them again; under
    /// [`maintenance::NonbasicAdjust::FlipDualInfeasible`] the nonbasics whose refined `d` changed
    /// sides are flipped, as the full check does.
    pub(crate) fn check_refined(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
        (adjust, scope): (
            maintenance::NonbasicAdjust,
            partition::scope::ColumnScope<'_>,
        ),
    ) -> Result<maintenance::Health, session::InvariantError> {
        let limit = tolerances.acceptance.residual;
        self.refine_primals(inverse, scaling, state)?;
        let mut primal = self.primal_residual(scaling, state, limit)?;
        let dual = self.refine_duals_scoped(inverse, scaling, state, limit, scope)?;
        if adjust == maintenance::NonbasicAdjust::FlipDualInfeasible
            && self.flip_infeasible(state, tolerances)? > 0
        {
            self.primal(inverse, scaling, state)?;
            self.refine_primals(inverse, scaling, state)?;
            primal = self.primal_residual(scaling, state, limit)?;
        }
        let solve = self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
        Ok(maintenance::Health::of(primal.and(dual), solve))
    }

    /// Applies bounded compensated iterative refinement (`r = -([A −I] x)`, `dx_B = B⁻¹ r`,
    /// `x_B += dx_B`) on the current clean factor so extreme-scale or borderline-conditioned
    /// vertices satisfy strict unscaled activity bounds without disturbing [`recompute::Recompute::primal`].
    pub(crate) fn refine_primals(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"recompute::refine_primals",
        };
        let rows = scaling.rows();
        let row_count = rows as usize;
        for _ in 0..6 {
            let (_, touched) = self.accumulate_full_residual(scaling, state, -1.0)?;
            self.pass_touching(state, touched);
            let max_res = self
                .rows
                .values()
                .iter()
                .take(row_count)
                .copied()
                .fold(0.0_f64, recompute::Recompute::larger);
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

    /// Recomputes `x`, iterative refinement `y = B^{-T} c_B`, and reduced costs `d` confined to `scope`.
    pub(crate) fn refine_duals_scoped(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerance: f64,
        scope: partition::scope::ColumnScope<'_>,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"recompute::refine_duals",
        };
        self.drop_held();
        let row_count = scaling.rows() as usize;

        for _ in 0..6 {
            let max_res = self.dual_residual(scaling, state)?;
            if max_res == 0.0 || !max_res.is_finite() {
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
                break;
            }
            inverse.btran(&self.positions, &mut self.duals, route::Purpose::Dual)?;
            if !self.correct_duals(state, scaling.rows(), inv_scale)? {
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
            largest = recompute::Recompute::larger(largest, state.costs().working(var)?);
        }
        let limit = tolerance * (1.0 + largest) + (256.0 * f64::EPSILON) * max_abs_dot;
        Ok(maintenance::Residual::of(residual, limit))
    }

    // `c_B − Bᵀy` by position, and its largest magnitude.
    fn dual_residual(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<f64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"recompute::refine_duals",
        };
        let row_count = scaling.rows() as usize;
        let structurals = scaling.structurals() as usize;
        let by_col = scaling.by_column();
        self.positions.clear();
        self.positions.set_lost();
        let pos_values = self.positions.values_mut();
        let y_slice = state.price().y().values();
        if pos_values.len() < row_count || y_slice.len() < row_count {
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
                recompute::dot_col_y(col_rows, col_vals, y_slice, missing)?
            } else {
                basic_ops = basic_ops.saturating_add(1);
                -*y_slice
                    .get(slot.saturating_sub(structurals))
                    .ok_or(missing)?
            };
            let res = cost - dot;
            *pos_values.get_mut(position.slot()).ok_or(missing)? = res;
            max_res = recompute::Recompute::larger(max_res, res);
        }
        self.charge(counter::Pass::over(basic_ops));
        Ok(max_res)
    }

    // Adds the solved correction, scaled back, to y. Whether any dual moved.
    fn correct_duals(
        &self,
        state: &mut state::State,
        rows: u32,
        inv_scale: f64,
    ) -> Result<bool, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"recompute::refine_duals",
        };
        let mut changed = false;
        let mut correct = |row: slot::Row| -> Result<(), session::InvariantError> {
            let dy = self.duals.value(row).unwrap_or(0.0) * inv_scale;
            if dy != 0.0 && dy.is_finite() {
                let prev = state.price().dual(row).ok_or(missing)?;
                state.add_dual(row, dy)?;
                changed |= state.price().dual(row).ok_or(missing)?.to_bits() != prev.to_bits();
            }
            Ok(())
        };
        if self.duals.tracking() == scattered::Index::Lost {
            (0..rows)
                .map(slot::Row::from_slot)
                .try_for_each(&mut correct)?;
        } else {
            self.duals
                .keys_slice()
                .iter()
                .copied()
                .try_for_each(&mut correct)?;
        }
        Ok(changed)
    }
}

fn residual_power_shift(max_res: f64) -> (i32, f64, f64) {
    // Power-of-two scaling preserves every mantissa bit while preventing sub-`ZERO` residuals on
    // small-magnitude basic variables from being dropped by `tidy` or sparse `ftran`/`btran`.
    let max_exp = max_res.log2().floor().clamp(-120.0, 20.0) as i32;
    let shift = (10_i32.saturating_sub(max_exp)).clamp(0, 60);
    (shift, 2.0_f64.powi(shift), 2.0_f64.powi(-shift))
}
