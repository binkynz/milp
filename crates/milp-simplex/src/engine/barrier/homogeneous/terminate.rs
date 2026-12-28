//! Residual evaluation and optimality/infeasibility termination checks.

use milp_core::index::IndexVec;
use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min};

use super::space::{Iterate, Residuals};
use super::{Engine, RAY_RATIO, RAY_TOL, TARGET_MARGIN};
use crate::engine::barrier::{BarrierOutcome, BarrierPoint};
use crate::error::Error;

impl Engine<'_> {
    /// Evaluates the linear residuals of the embedding at `point`.
    pub(super) fn residuals(&self, point: &Iterate) -> Result<Residuals, Error> {
        let mut primal = self.ctx.form.mul(&point.x)?;
        for (row, slot) in primal.iter_mut() {
            *slot = *self.ctx.form.rhs().get_checked(row)? * point.tau - *slot;
        }
        let mut dual = self.ctx.form.mul_transpose(&point.y)?;
        for (col, slot) in dual.iter_mut() {
            *slot = *self.ctx.form.costs().get_checked(col)? * point.tau
                - *slot
                - *point.z.get_checked(col)?;
        }
        let mut cap = IndexVec::with_capacity(self.ctx.form.caps().len());
        let primal_obj = self
            .ctx
            .form
            .costs()
            .dot(&point.x)
            .ok_or(Error::DimensionMismatch)?;
        let mut dual_obj = self
            .ctx
            .form
            .rhs()
            .dot(&point.y)
            .ok_or(Error::DimensionMismatch)?;
        for (slot, entry) in self.ctx.form.caps().iter() {
            let multiplier = *point.cap_dual.get_checked(slot)?;
            *dual.get_checked_mut(entry.col)? += multiplier;
            dual_obj -= entry.bound * multiplier;
            let _ = cap.push(
                entry.bound * point.tau
                    - *point.x.get_checked(entry.col)?
                    - *point.cap_slack.get_checked(slot)?,
            )?;
        }
        Ok(Residuals {
            primal,
            cap,
            dual,
            gap: point.kappa + primal_obj - dual_obj,
            primal_obj,
            dual_obj,
        })
    }

    /// Returns a terminal outcome once the iterate proves one.
    pub(super) fn classify(&self, residuals: &Residuals) -> Result<Option<BarrierOutcome>, Error> {
        if let Some(point) = self.optimal_point(residuals)? {
            return Ok(Some(BarrierOutcome::Optimal(point)));
        }
        let tau = self.state.point.tau;
        let kappa = self.state.point.kappa;
        if !tau.is_finite()
            || !kappa.is_finite()
            || !residuals.primal_obj.is_finite()
            || !residuals.dual_obj.is_finite()
            || kappa.total_cmp(&(RAY_RATIO * tau)).is_le()
        {
            return Ok(None);
        }
        if residuals.dual_obj.total_cmp(&0.0).is_gt() {
            let mut worst = Peak::ZERO;
            for (col, &value) in residuals.dual.iter() {
                worst.raise((*self.ctx.form.costs().get_checked(col)? * tau - value).abs());
            }
            let worst = worst.get();
            if worst.is_finite() && worst.total_cmp(&(RAY_TOL * residuals.dual_obj)).is_le() {
                return Ok(Some(BarrierOutcome::PrimalInfeasible));
            }
        }
        if residuals.primal_obj.total_cmp(&0.0).is_lt() {
            let mut worst = Peak::ZERO;
            for (row, &value) in residuals.primal.iter() {
                worst.raise((*self.ctx.form.rhs().get_checked(row)? * tau - value).abs());
            }
            for (slot, &value) in residuals.cap.iter() {
                let entry = self
                    .ctx
                    .form
                    .caps()
                    .get(slot)
                    .ok_or(Error::DimensionMismatch)?;
                worst.raise((entry.bound * tau - value).abs());
            }
            let worst = worst.get();
            if worst.is_finite() && worst.total_cmp(&(RAY_TOL * -residuals.primal_obj)).is_le() {
                return Ok(Some(BarrierOutcome::DualInfeasible));
            }
        }
        Ok(None)
    }

    /// Recovers the original-space point when both the embedding and the unscaled
    /// residuals meet the policy tolerances.
    pub(super) fn optimal_point(
        &self,
        residuals: &Residuals,
    ) -> Result<Option<BarrierPoint>, Error> {
        let tau = self.state.point.tau;
        if !tau.is_finite() || tau.total_cmp(&0.0).is_le() {
            return Ok(None);
        }
        let primal_tol = TARGET_MARGIN * self.ctx.numerics.primal_tol().get();
        let dual_tol = TARGET_MARGIN * self.ctx.numerics.dual_tol().get();
        let mut is_close = residuals
            .primal
            .norm_inf()
            .total_cmp(&(primal_tol * tau * self.ctx.rhs_scale))
            .is_le()
            && residuals
                .dual
                .norm_inf()
                .total_cmp(&(dual_tol * tau * self.ctx.cost_scale))
                .is_le();
        for (slot, &value) in residuals.cap.iter() {
            let entry = self
                .ctx
                .form
                .caps()
                .get(slot)
                .ok_or(Error::DimensionMismatch)?;
            let scale = 1.0 + entry.bound.abs();
            is_close &= value.abs().total_cmp(&(primal_tol * tau * scale)).is_le();
        }
        if !is_close {
            return Ok(None);
        }
        let primal_obj = self.ctx.form.unscale_objective(residuals.primal_obj / tau);
        let dual_obj = self.ctx.form.unscale_objective(residuals.dual_obj / tau);
        let total = primal_obj + self.ctx.form.offset();
        if !primal_obj.is_finite() || !dual_obj.is_finite() || !total.is_finite() {
            return Ok(None);
        }
        // Both objectives share the offset, so the gap is taken before adding it.
        let gap = (primal_obj - dual_obj).abs();
        // The offset may cancel the objective, so it takes part in the scale.
        let scale = 1.0 + f64_max(total.abs(), self.ctx.form.offset().abs());
        if gap
            .total_cmp(&(f64_min(primal_tol, dual_tol) * scale))
            .is_gt()
        {
            return Ok(None);
        }
        let mut x = self.state.point.x.clone();
        let mut y = self.state.point.y.clone();
        for value in x.as_mut_slice() {
            *value /= tau;
        }
        for value in y.as_mut_slice() {
            *value /= tau;
        }
        let point = self.ctx.form.recover(self.ctx.view, &x, &y)?;
        let accuracy = point.accuracy(self.ctx.view)?;
        let is_accurate = accuracy
            .primal
            .total_cmp(&self.ctx.numerics.primal_tol().get())
            .is_le()
            && accuracy
                .dual
                .total_cmp(&self.ctx.numerics.dual_tol().get())
                .is_le();
        Ok(is_accurate.then_some(point))
    }
}
