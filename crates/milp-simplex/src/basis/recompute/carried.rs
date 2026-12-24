//! Repricing a carried iterate and measuring its residuals in the same walk over the matrix.

use milp_core::util;

use crate::basis::{inverse, maintenance, recompute};
use crate::{policy, scale, session, state};

const SITE: session::InvariantError = session::InvariantError {
    at: &"recompute::reprice_carried",
};

impl recompute::Recompute {
    /// [`recompute::Recompute::reprice`] that also measures the carried `x`: the walk over the columns that
    /// yields `d` sums `[A -I] x` before any nonbasic flips. An iterate beyond tolerance, or too
    /// large for one, is left unflipped for the rebuild it needs.
    pub(crate) fn reprice_carried(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &mut state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        let tolerance = tolerances.acceptance.residual;
        self.pass_over(scaling, state);
        let largest = self.solve_duals(inverse, state)?;

        let rows = scaling.rows() as usize;
        self.rows.clear();
        self.rows.set_lost();
        self.comp.resize(rows, 0.0);
        self.comp.fill(0.0);
        let sums = self.rows.values_mut().get_mut(..rows).ok_or(SITE)?;
        let dual = state.load_duals_summing(&self.duals, scaling, (sums, &mut self.comp))?;

        let (mut primal, mut widest): (f64, f64) = (0.0, 0.0);
        let values = state.primal().values();
        let (structural, logical) = values
            .split_at_checked(scaling.structurals() as usize)
            .ok_or(SITE)?;
        for &value in structural {
            widest = recompute::Recompute::larger(widest, value);
        }
        for ((&sum, &comp), &value) in self.rows.values().iter().zip(&self.comp).zip(logical) {
            let (mut sum, mut comp) = (sum, comp);
            util::neumaier_add(&mut sum, &mut comp, -value);
            widest = recompute::Recompute::larger(widest, value);
            primal = recompute::Recompute::larger(primal, sum + comp);
        }
        self.rows.clear();

        let residual = within(primal, tolerance * (1.0 + widest * scaling.largest()))
            .and(within(dual, tolerance * (1.0 + largest)));
        if residual == maintenance::Residual::Within {
            self.flip_infeasible(state, tolerances)?;
        }
        Ok(residual)
    }
}

// No residual is within a limit that overflowed.
fn within(residual: f64, limit: f64) -> maintenance::Residual {
    if limit.is_finite() {
        maintenance::Residual::of(residual, limit)
    } else {
        maintenance::Residual::Beyond
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_that_overflowed_holds_nothing() {
        assert_eq!(within(1.0, 1.0), maintenance::Residual::Within);
        assert_eq!(within(1.0, 0.5), maintenance::Residual::Beyond);
        for (residual, limit) in [(0.0, f64::INFINITY), (0.0, f64::NAN), (f64::NAN, 1.0)] {
            assert_eq!(within(residual, limit), maintenance::Residual::Beyond);
        }
    }
}
