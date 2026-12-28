//! Mehrotra predictor-corrector step computation with split primal/dual step lengths.

use milp_core::clock::CounterFamily;
use milp_core::index::IndexVec;
use milp_core::util::{f64_max, f64_min, u64_to_f64, usize_to_u64};

use super::space::{Condensed, Iterate, Residuals, Search, StepLengths, Targets, TauColumn};
use super::{
    BOUNDARY_FRACTION, Engine, MAX_REFINEMENTS, PRIMAL_REGULARIZATION, RECENTER, REFINE_FLOOR,
    REFINE_TOL, SHORT_STEP,
};
use crate::counter::RunControl;
use crate::engine::barrier::standard::{StdCap, StdCol, StdRow};
use crate::error::{Error, Stage};

/// Linear residuals, complementarity targets, and reduction factor for one Newton solve.
#[derive(Clone, Copy)]
struct NewtonRhs<'a> {
    residuals: &'a Residuals,
    targets: &'a Targets,
    eta: f64,
}

/// Eliminated right-hand side for one Newton solve.
struct EliminationRhs {
    primal: IndexVec<StdRow, f64>,
    dual: IndexVec<StdCol, f64>,
    cap_rest: IndexVec<StdCap, f64>,
    gap: f64,
    tau: f64,
}

impl Engine<'_> {
    /// Predicts with split primal/dual affine steps, picks the centering weight from
    /// `(mu_aff / mu)^3`, corrects, and returns the damped split step lengths.
    pub(super) fn search_direction(
        &mut self,
        residuals: &Residuals,
        column: &TauColumn,
        control: &mut RunControl<'_>,
    ) -> Result<Search, Error> {
        let pairs = self.complementarity_pairs();
        let mu = self.state.point.complementarity()? / pairs;
        let affine_targets = self.targets(0.0, None)?;
        let affine = self.direction(residuals, column, &affine_targets, 1.0, control)?;
        let affine_steps = self.state.point.max_steps(&affine)?;
        let mu_aff = self
            .state
            .point
            .complementarity_after(affine_steps, &affine)?
            / pairs;
        if !mu.is_finite() || !mu_aff.is_finite() || mu.total_cmp(&0.0).is_le() {
            return Err(Error::NumericalFailure {
                stage: Stage::BarrierStep,
            });
        }
        let ratio = f64_max(mu_aff / mu, 0.0);
        let sigma = f64_min(ratio * ratio * ratio, 1.0);

        let targets = self.targets(sigma * mu, Some(&affine))?;
        let mut eta = 1.0 - sigma;
        let mut dir = self.direction(residuals, column, &targets, eta, control)?;
        let mut steps = self.state.point.max_steps(&dir)?;
        if steps.min().total_cmp(&SHORT_STEP).is_lt() {
            let targets = self.targets(RECENTER * mu, None)?;
            let centered_eta = 1.0 - RECENTER;
            let centered = self.direction(residuals, column, &targets, centered_eta, control)?;
            let centered_steps = self.state.point.max_steps(&centered)?;
            if centered_steps.min().total_cmp(&steps.min()).is_gt() {
                dir = centered;
                steps = centered_steps;
                eta = centered_eta;
            }
        }
        Ok(Search {
            dir,
            steps: steps.scaled(BOUNDARY_FRACTION),
            eta,
        })
    }

    fn complementarity_pairs(&self) -> f64 {
        u64_to_f64(
            usize_to_u64(self.ctx.form.col_count())
                .saturating_add(usize_to_u64(self.ctx.form.caps().len()))
                .saturating_add(1),
        )
    }

    /// Refreshes the diagonal weights from the current iterate.
    pub(super) fn update_weights(&mut self) -> Result<(), Error> {
        let len = self.state.weights.len();
        for col_idx in 0..len {
            let col = StdCol::new(u32::try_from(col_idx).map_err(|_| Error::DimensionMismatch)?);
            let x = Self::divisor(*self.state.point.x.get_checked(col)?)?;
            *self.state.weights.get_checked_mut(col)? =
                *self.state.point.z.get_checked(col)? / x + PRIMAL_REGULARIZATION;
        }
        for (slot, entry) in self.ctx.form.caps().iter() {
            *self.state.weights.get_checked_mut(entry.col)? += self.cap_ratio(slot)?;
        }
        for value in self.state.weights.as_mut_slice() {
            *value = 1.0 / *value;
        }
        Ok(())
    }

    /// Returns `v / w` for the cap at `slot`.
    fn cap_ratio(&self, slot: StdCap) -> Result<f64, Error> {
        Ok(*self.state.point.cap_dual.get_checked(slot)?
            / Self::divisor(*self.state.point.cap_slack.get_checked(slot)?)?)
    }

    /// Builds complementarity targets `center - x z`, less the second-order term of `affine`.
    fn targets(&self, center: f64, affine: Option<&Iterate>) -> Result<Targets, Error> {
        let point = &self.state.point;
        let mut out = Targets {
            xz: IndexVec::with_capacity(point.x.len()),
            cap: IndexVec::with_capacity(point.cap_slack.len()),
            tau_kappa: center - point.tau * point.kappa,
        };
        for (col, &x) in point.x.iter() {
            let mut value = center - x * *point.z.get_checked(col)?;
            if let Some(dir) = affine {
                value -= *dir.x.get_checked(col)? * *dir.z.get_checked(col)?;
            }
            let _ = out.xz.push(value)?;
        }
        for (slot, &slack) in point.cap_slack.iter() {
            let mut value = center - slack * *point.cap_dual.get_checked(slot)?;
            if let Some(dir) = affine {
                value -= *dir.cap_slack.get_checked(slot)? * *dir.cap_dual.get_checked(slot)?;
            }
            let _ = out.cap.push(value)?;
        }
        if let Some(dir) = affine {
            out.tau_kappa -= dir.tau * dir.kappa;
        }
        Ok(out)
    }

    /// Solves for the part of the direction proportional to `d tau`.
    ///
    /// Reports [`Error::NumericalFailure`] unless the pivot is finite and positive.
    pub(super) fn tau_column(&mut self, control: &mut RunControl<'_>) -> Result<TauColumn, Error> {
        // Costs shifted by the cap coupling `u v / w`.
        let mut lean = self.ctx.form.costs().clone();
        for (slot, entry) in self.ctx.form.caps().iter() {
            let ratio = self.cap_ratio(slot)?;
            *lean.get_checked_mut(entry.col)? -= entry.bound * ratio;
        }
        let Condensed { y, x } = self.condensed_solve(self.ctx.form.rhs(), &lean, control)?;
        // `kappa / tau + b^T y - c^T x + u^T (v / w) (u - x)` collapses to this sum of
        // squares, which stays positive where the direct form would cancel.
        let mut pivot = self.state.point.kappa / Self::divisor(self.state.point.tau)?;
        for (col, &value) in x.iter() {
            let inverse = *self.state.point.z.get_checked(col)?
                / Self::divisor(*self.state.point.x.get_checked(col)?)?;
            pivot += (inverse + PRIMAL_REGULARIZATION) * value * value;
        }
        for (row, &value) in y.iter() {
            pivot += *self.state.factor.shifts().get_checked(row)? * value * value;
        }
        for (slot, entry) in self.ctx.form.caps().iter() {
            let ratio = self.cap_ratio(slot)?;
            let slide = entry.bound - *x.get_checked(entry.col)?;
            pivot += ratio * slide * slide;
        }
        let pivot = Self::divisor(pivot)?;
        Ok(TauColumn { y, x, pivot })
    }

    /// Solves the condensed system for the given right-hand sides.
    fn condensed_solve(
        &mut self,
        primal: &IndexVec<StdRow, f64>,
        dual: &IndexVec<StdCol, f64>,
        control: &mut RunControl<'_>,
    ) -> Result<Condensed, Error> {
        let mut weighted = dual.clone();
        for (col, slot) in weighted.iter_mut() {
            *slot *= *self.state.weights.get_checked(col)?;
        }
        let mut rhs = self.ctx.form.mul(&weighted)?;
        if rhs.axpy(1.0, primal).is_err() {
            return Err(Error::DimensionMismatch);
        }
        let y = self
            .state
            .factor
            .solve(self.ctx.form, &self.state.weights, &rhs, control)?;
        let mut x = self.ctx.form.mul_transpose(&y)?;
        for (col, slot) in x.iter_mut() {
            *slot = (*slot - *dual.get_checked(col)?) * *self.state.weights.get_checked(col)?;
        }
        let _ = control.record(CounterFamily::Scan, self.ctx.scan_ops);
        if !y.norm_inf().is_finite() || !x.norm_inf().is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::BarrierCondensed,
            });
        }
        Ok(Condensed { y, x })
    }

    /// Solves the Newton system that reduces every linear residual by factor `1 - eta`.
    fn direction(
        &mut self,
        residuals: &Residuals,
        column: &TauColumn,
        targets: &Targets,
        eta: f64,
        control: &mut RunControl<'_>,
    ) -> Result<Iterate, Error> {
        let mut dir = self.reduced_direction(residuals, column, targets, eta, control)?;
        let accepted = REFINE_TOL * eta * residuals.norm() + REFINE_FLOOR;
        let mut error = self.newton_error(residuals, &dir, eta)?;
        let mut norm = error.norm();
        if norm.total_cmp(&accepted).is_le() {
            return Ok(dir);
        }
        let settled = Targets {
            xz: IndexVec::constant(self.state.point.x.len(), 0.0),
            cap: IndexVec::constant(self.state.point.cap_slack.len(), 0.0),
            tau_kappa: 0.0,
        };
        for _ in 0..MAX_REFINEMENTS {
            if norm.total_cmp(&accepted).is_le() || control.is_stopped() {
                break;
            }
            let mut trial = match self.reduced_direction(&error, column, &settled, 1.0, control) {
                Ok(trial) => trial,
                Err(Error::NumericalFailure { .. }) => break,
                Err(other) => return Err(other),
            };
            trial.advance(StepLengths::uniform(1.0), &dir)?;
            let next = self.newton_error(residuals, &trial, eta)?;
            let _ = control.record(CounterFamily::Scan, self.ctx.scan_ops);
            let next_norm = next.norm();
            if !next_norm.is_finite() || next_norm.total_cmp(&(0.5 * norm)).is_gt() {
                break;
            }
            dir = trial;
            norm = next_norm;
            error = next;
        }
        Ok(dir)
    }

    /// Returns the part of `eta * residuals` that `dir` fails to remove.
    pub(super) fn newton_error(
        &self,
        residuals: &Residuals,
        dir: &Iterate,
        eta: f64,
    ) -> Result<Residuals, Error> {
        let mut error = self.residuals(dir)?;
        if error.primal.axpy(eta, &residuals.primal).is_err()
            || error.cap.axpy(eta, &residuals.cap).is_err()
            || error.dual.axpy(eta, &residuals.dual).is_err()
        {
            return Err(Error::DimensionMismatch);
        }
        error.gap += eta * residuals.gap;
        Ok(error)
    }

    /// Solves the Newton system once by elimination.
    fn reduced_direction(
        &mut self,
        residuals: &Residuals,
        column: &TauColumn,
        targets: &Targets,
        eta: f64,
        control: &mut RunControl<'_>,
    ) -> Result<Iterate, Error> {
        let newton = NewtonRhs {
            residuals,
            targets,
            eta,
        };
        let mut rhs = self.elimination_rhs(newton)?;
        let Condensed {
            y: mut dy,
            x: mut dx,
        } = self.condensed_solve(&rhs.primal, &rhs.dual, control)?;
        rhs.gap += self
            .ctx
            .form
            .costs()
            .dot(&dx)
            .ok_or(Error::DimensionMismatch)?
            - self
                .ctx
                .form
                .rhs()
                .dot(&dy)
                .ok_or(Error::DimensionMismatch)?;
        for (slot, entry) in self.ctx.form.caps().iter() {
            let ratio = self.cap_ratio(slot)?;
            rhs.gap += entry.bound * ratio * *dx.get_checked(entry.col)?;
        }
        let dtau = rhs.gap / Self::divisor(column.pivot)?;
        if dy.axpy(dtau, &column.y).is_err() || dx.axpy(dtau, &column.x).is_err() {
            return Err(Error::DimensionMismatch);
        }
        let condensed = Condensed { y: dy, x: dx };
        self.recover_direction(newton, &rhs, dtau, condensed)
    }

    fn elimination_rhs(&self, newton: NewtonRhs<'_>) -> Result<EliminationRhs, Error> {
        let point = &self.state.point;
        let tau = Self::divisor(point.tau)?;
        let mut primal = newton.residuals.primal.clone();
        for value in primal.as_mut_slice() {
            *value *= newton.eta;
        }
        let mut dual: IndexVec<StdCol, f64> = IndexVec::with_capacity(point.x.len());
        for (col, &x) in point.x.iter() {
            let x = Self::divisor(x)?;
            let _ = dual.push(
                newton.eta * *newton.residuals.dual.get_checked(col)?
                    - *newton.targets.xz.get_checked(col)? / x,
            )?;
        }
        let mut cap_rest: IndexVec<StdCap, f64> = IndexVec::with_capacity(point.cap_slack.len());
        let mut gap = newton.eta * newton.residuals.gap + newton.targets.tau_kappa / tau;
        for (slot, entry) in self.ctx.form.caps().iter() {
            let rest = (*newton.targets.cap.get_checked(slot)?
                - *point.cap_dual.get_checked(slot)?
                    * newton.eta
                    * *newton.residuals.cap.get_checked(slot)?)
                / Self::divisor(*point.cap_slack.get_checked(slot)?)?;
            *dual.get_checked_mut(entry.col)? += rest;
            gap += entry.bound * rest;
            let _ = cap_rest.push(rest)?;
        }
        Ok(EliminationRhs {
            primal,
            dual,
            cap_rest,
            gap,
            tau,
        })
    }

    fn recover_direction(
        &self,
        newton: NewtonRhs<'_>,
        rhs: &EliminationRhs,
        dtau: f64,
        condensed: Condensed,
    ) -> Result<Iterate, Error> {
        let point = &self.state.point;
        let mut dz: IndexVec<StdCol, f64> = IndexVec::with_capacity(condensed.x.len());
        for (col, &delta) in condensed.x.iter() {
            let value = (*newton.targets.xz.get_checked(col)? - *point.z.get_checked(col)? * delta)
                / *point.x.get_checked(col)?;
            let _ = dz.push(value)?;
        }
        let mut cap_slack = IndexVec::with_capacity(rhs.cap_rest.len());
        let mut cap_dual = IndexVec::with_capacity(rhs.cap_rest.len());
        for (slot, entry) in self.ctx.form.caps().iter() {
            let ratio = self.cap_ratio(slot)?;
            let slide = entry.bound * dtau - *condensed.x.get_checked(entry.col)?;
            let _ =
                cap_slack.push(newton.eta * *newton.residuals.cap.get_checked(slot)? + slide)?;
            let _ = cap_dual.push(*rhs.cap_rest.get_checked(slot)? - ratio * slide)?;
        }
        let kappa = (newton.targets.tau_kappa - point.kappa * dtau) / rhs.tau;
        let dir = Iterate {
            x: condensed.x,
            z: dz,
            cap_slack,
            cap_dual,
            y: condensed.y,
            tau: dtau,
            kappa,
        };
        if dir.is_finite() {
            Ok(dir)
        } else {
            Err(Error::NumericalFailure {
                stage: Stage::BarrierDirection,
            })
        }
    }
}
