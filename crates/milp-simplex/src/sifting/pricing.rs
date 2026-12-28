//! Pricing of pinned columns against restricted duals and Farkas rays.

use milp_core::index::IndexVec;
use milp_core::util::{i64_to_f64, sort_by_score_desc};

use super::{BOUND_ROUNDOFF, SiftingEngine};
use crate::basis::SimplexCore;
use crate::counter::StopKind;
use crate::error::Error;
use crate::slot::{Col, Row, Var};
use crate::state;

/// Row multipliers priced and the cost each column starts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Objective {
    /// Optimal duals against the minimization costs.
    Cost,
    /// Infeasibility multipliers against zero costs.
    Farkas,
}

/// Column scored for entering or leaving the working set.
#[derive(Clone, Copy, Debug)]
pub(super) struct Candidate {
    pub(super) var: Var,
    pub(super) score: f64,
}

/// Contribution of one column to the total of a Farkas proof.
#[derive(Clone, Copy, Debug)]
struct Term {
    value: f64,
    /// Sum of absolute values that the roundoff of `value` and of the total scales with.
    magnitude: f64,
}

impl Candidate {
    /// Orders `candidates` by descending score, then ascending column.
    pub(super) fn rank(candidates: &mut [Candidate]) {
        sort_by_score_desc(candidates, |cand| cand.score, |cand| cand.var);
    }
}

impl SiftingEngine<'_, '_> {
    /// Loads the optimal duals of the restricted model.
    pub(super) fn load_duals(&mut self, sub_core: &SimplexCore) -> Result<(), Error> {
        for (row, slot) in self.multipliers.iter_mut() {
            let scaled = Self::entry(sub_core.state().dual(), row)?;
            let unscaled = sub_core.scaling().unscale_dual(row, scaled);
            *slot = self.core.scaling().scale_dual(row, unscaled);
            if !slot.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: "sifting_duals",
                });
            }
        }
        Ok(())
    }

    /// Loads an unscaled Farkas ray, normalized to a largest scaled entry of one.
    pub(super) fn load_farkas(&mut self, farkas: &IndexVec<Row, f64>) -> Result<(), Error> {
        let mut largest = 0.0_f64;
        for (row, slot) in self.multipliers.iter_mut() {
            let scaled = self
                .core
                .scaling()
                .scale_dual(row, Self::entry(farkas, row)?);
            if !scaled.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: "sifting_farkas",
                });
            }
            largest = largest.max(scaled.abs());
            *slot = scaled;
        }
        if largest <= 0.0 {
            return Err(Error::NumericalFailure {
                stage: "sifting_farkas",
            });
        }
        for slot in self.multipliers.as_mut_slice() {
            *slot /= largest;
        }
        Ok(())
    }

    /// Collects into `priced` the pinned columns whose reduced cost improves `objective`,
    /// most violated first and at most one batch of them.
    pub(super) fn price(&mut self, objective: Objective) -> Result<Option<StopKind>, Error> {
        self.priced.clear();
        for var in self.model.bounds().keys() {
            if self.active.contains(var) {
                continue;
            }
            let (rc, tol) = self.reduced_cost(var, objective)?;
            let status = Self::entry(&self.resting, var)?;
            let score = status.dual_violation(rc, tol);
            if score > 0.0 {
                self.priced.push(Candidate { var, score });
            }
            if let Some(stop) = self.tick(self.col_ops(var)) {
                return Ok(Some(stop));
            }
        }
        Candidate::rank(&mut self.priced);
        self.priced.truncate(self.batch_limit());
        Ok(self.flush_ops())
    }

    /// Returns the scaled reduced cost of `var` and its dual tolerance.
    ///
    /// The tolerance depends on the starting cost only. Scaling it by the largest term
    /// summed would hide a genuine violation behind large terms that cancel.
    pub(super) fn reduced_cost(&self, var: Var, objective: Objective) -> Result<(f64, f64), Error> {
        let init = match objective {
            Objective::Cost => Self::entry(self.core.state().costs(), var)?,
            Objective::Farkas => 0.0,
        };
        let (rc, _) = self.summed_cost(var, init)?;
        Ok((rc, self.dual_tol(init)))
    }

    /// Returns the scaled reduced cost of `var` from the cost `init`, and the sum of the
    /// absolute terms behind it.
    fn summed_cost(&self, var: Var, init: f64) -> Result<(f64, f64), Error> {
        let (rows, coeffs) = self.model.col(var).ok_or(Error::DimensionMismatch)?;
        let mut rc = init;
        let mut magnitude = init.abs();
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            let entry = self.core.scaling().scale_coeff(row, var, i64_to_f64(coeff));
            let term = entry * Self::entry(&self.multipliers, row)?;
            rc -= term;
            magnitude += term.abs();
        }
        if !rc.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "sifting_reduced_cost",
            });
        }
        Ok((rc, magnitude))
    }

    /// Returns the scan operations needed to price `var`.
    pub(super) fn col_ops(&self, var: Var) -> usize {
        self.model.by_col().line_len(var.get()).saturating_add(1)
    }

    /// Checks that the loaded ray proves the full model infeasible.
    ///
    /// Every point satisfies `sum_j d_j x_j - sum_i f_i s_i = 0` for `d = A^T f`, so the
    /// ray is a proof when the maximum of that sum over all working bounds is negative by
    /// more than the roundoff it may carry.
    pub(super) fn is_farkas_proof(&mut self) -> Result<bool, Error> {
        let proof = self.is_ray_total_negative();
        // The proof is complete, so a stop waits for the caller.
        let _ = self.flush_ops();
        proof
    }

    fn is_ray_total_negative(&mut self) -> Result<bool, Error> {
        let mut total = 0.0;
        let mut magnitude = 0.0;
        for var in self.model.bounds().keys() {
            let _ = self.tick(self.col_ops(var));
            let (rc, rc_magnitude) = self.summed_cost(var, 0.0)?;
            let col = state::structural_col(var);
            let Some(term) = self.largest_term(col, rc, rc_magnitude)? else {
                return Ok(false);
            };
            total += term.value;
            magnitude += term.magnitude;
        }
        let _ = self.tick(self.multipliers.len());
        for (row, &multiplier) in self.multipliers.iter() {
            let col = state::logical_col(self.model.var_count(), row)?;
            // A multiplier is not a sum, so it carries no roundoff of its own.
            let Some(term) = self.largest_term(col, multiplier, 0.0)? else {
                return Ok(false);
            };
            total += term.value;
            magnitude += term.magnitude;
        }
        let margin = self.core.policy().primal_tol().get() + BOUND_ROUNDOFF * magnitude;
        Ok(total.is_finite() && total < -margin)
    }

    /// Returns the maximum of `-rc * x` over the working bounds of `col`, or `None` when it
    /// is unbounded.
    ///
    /// `rc_magnitude` sums the absolute terms behind `rc`. Roundoff in `rc` may flip its
    /// sign, so it is weighed by the larger bound.
    fn largest_term(&self, col: Col, rc: f64, rc_magnitude: f64) -> Result<Option<Term>, Error> {
        let (lower, upper) = self
            .core
            .state()
            .scaled_col_bounds(col, self.core.scaling())?;
        let bound = if rc > 0.0 { lower } else { upper };
        let value = match bound {
            Some(bound) => -rc * bound,
            None if rc.abs() <= self.core.policy().zero_tol().get() => 0.0,
            None => return Ok(None),
        };
        let widest = lower
            .into_iter()
            .chain(upper)
            .fold(0.0_f64, |acc, bound| acc.max(bound.abs()));
        Ok(Some(Term {
            value,
            magnitude: value.abs() + rc_magnitude * widest,
        }))
    }
}
