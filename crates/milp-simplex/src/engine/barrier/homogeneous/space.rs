//! Homogeneous self-dual iterate, step-length, residual, and Newton data types.

use milp_core::index::{IndexVec, Key};
use milp_core::units::Peak;
use milp_core::util::f64_min;

use crate::counter::StopKind;
use crate::engine::barrier::standard::{StdCap, StdCol, StdRow};
use crate::error::{Error, Stage};

/// Split primal and dual step lengths in `[0, 1]`.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepLengths {
    pub(super) primal: f64,
    pub(super) dual: f64,
}

impl StepLengths {
    /// Returns identical primal and dual step lengths.
    pub(super) const fn uniform(step: f64) -> Self {
        Self {
            primal: step,
            dual: step,
        }
    }

    /// Returns the smaller of the primal and dual step lengths, propagating `NaN`.
    pub(super) fn min(self) -> f64 {
        f64_min(self.primal, self.dual)
    }

    /// Scales both step lengths by `factor`.
    pub(super) fn scaled(self, factor: f64) -> Self {
        Self {
            primal: factor * self.primal,
            dual: factor * self.dual,
        }
    }

    /// Returns `true` when both step lengths are finite.
    pub(super) fn is_finite(self) -> bool {
        self.primal.is_finite() && self.dual.is_finite()
    }
}

/// Point or direction in the homogeneous primal-dual space.
#[derive(Clone, Debug)]
pub(super) struct Iterate {
    pub(super) x: IndexVec<StdCol, f64>,
    pub(super) z: IndexVec<StdCol, f64>,
    pub(super) cap_slack: IndexVec<StdCap, f64>,
    pub(super) cap_dual: IndexVec<StdCap, f64>,
    pub(super) y: IndexVec<StdRow, f64>,
    pub(super) tau: f64,
    pub(super) kappa: f64,
}

impl Iterate {
    /// Returns the largest split primal and dual steps in `[0, 1]` along `dir` that keep
    /// all sign-constrained entries nonnegative.
    ///
    /// Reports [`Error::NumericalFailure`] when any sign-constrained entry is not finite.
    pub(super) fn max_steps(&self, dir: &Iterate) -> Result<StepLengths, Error> {
        let mut primal = Self::scalar_step(self.tau, dir.tau, 1.0)?;
        primal = Self::table_step(&self.x, &dir.x, primal)?;
        primal = Self::table_step(&self.cap_slack, &dir.cap_slack, primal)?;

        let mut dual = Self::scalar_step(self.kappa, dir.kappa, 1.0)?;
        dual = Self::table_step(&self.z, &dir.z, dual)?;
        dual = Self::table_step(&self.cap_dual, &dir.cap_dual, dual)?;
        Ok(StepLengths { primal, dual })
    }

    fn table_step<K: Key>(
        values: &IndexVec<K, f64>,
        dirs: &IndexVec<K, f64>,
        mut step: f64,
    ) -> Result<f64, Error> {
        for (key, &value) in values.iter() {
            step = Self::scalar_step(value, *dirs.get_checked(key)?, step)?;
        }
        Ok(step)
    }

    pub(super) fn scalar_step(value: f64, dir: f64, step: f64) -> Result<f64, Error> {
        if !value.is_finite() || !dir.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::BarrierStep,
            });
        }
        Ok(if dir.total_cmp(&0.0).is_lt() {
            f64_min(step, value / -dir)
        } else {
            step
        })
    }

    /// Returns `true` when every entry is finite.
    pub(super) fn is_finite(&self) -> bool {
        self.tau.is_finite()
            && self.kappa.is_finite()
            && self.x.norm_inf().is_finite()
            && self.z.norm_inf().is_finite()
            && self.cap_slack.norm_inf().is_finite()
            && self.cap_dual.norm_inf().is_finite()
            && self.y.norm_inf().is_finite()
    }

    /// Advances primal variables `(x, cap_slack, tau)` by `steps.primal` and dual
    /// variables `(y, z, cap_dual, kappa)` by `steps.dual`.
    pub(super) fn advance(&mut self, steps: StepLengths, dir: &Iterate) -> Result<(), Error> {
        if self.x.axpy(steps.primal, &dir.x).is_err()
            || self.cap_slack.axpy(steps.primal, &dir.cap_slack).is_err()
            || self.z.axpy(steps.dual, &dir.z).is_err()
            || self.cap_dual.axpy(steps.dual, &dir.cap_dual).is_err()
            || self.y.axpy(steps.dual, &dir.y).is_err()
        {
            return Err(Error::DimensionMismatch);
        }
        self.tau += steps.primal * dir.tau;
        self.kappa += steps.dual * dir.kappa;
        Ok(())
    }

    pub(super) fn complementarity(&self) -> Result<f64, Error> {
        Ok(self.x.dot(&self.z).ok_or(Error::DimensionMismatch)?
            + self
                .cap_slack
                .dot(&self.cap_dual)
                .ok_or(Error::DimensionMismatch)?
            + self.tau * self.kappa)
    }

    /// Computes complementarity after hypothetically stepping along `dir` by `steps`.
    pub(super) fn complementarity_after(
        &self,
        steps: StepLengths,
        dir: &Iterate,
    ) -> Result<f64, Error> {
        let mut sum = (self.tau + steps.primal * dir.tau) * (self.kappa + steps.dual * dir.kappa);
        for (col, &x) in self.x.iter() {
            let next_x = x + steps.primal * *dir.x.get_checked(col)?;
            let next_z = *self.z.get_checked(col)? + steps.dual * *dir.z.get_checked(col)?;
            sum += next_x * next_z;
        }
        for (slot, &slack) in self.cap_slack.iter() {
            let next_w = slack + steps.primal * *dir.cap_slack.get_checked(slot)?;
            let next_v =
                *self.cap_dual.get_checked(slot)? + steps.dual * *dir.cap_dual.get_checked(slot)?;
            sum += next_w * next_v;
        }
        Ok(sum)
    }
}

/// Right-hand sides of the three linear feasibility blocks and the gap row.
#[derive(Clone, Debug)]
pub(super) struct Residuals {
    pub(super) primal: IndexVec<StdRow, f64>,
    pub(super) cap: IndexVec<StdCap, f64>,
    pub(super) dual: IndexVec<StdCol, f64>,
    pub(super) gap: f64,
    pub(super) primal_obj: f64,
    pub(super) dual_obj: f64,
}

impl Residuals {
    /// Returns the largest absolute residual, or `NaN` if any residual is `NaN`.
    pub(super) fn norm(&self) -> f64 {
        let mut peak = Peak::ZERO;
        peak.raise(self.primal.norm_inf());
        peak.raise(self.cap.norm_inf());
        peak.raise(self.dual.norm_inf());
        peak.raise(self.gap.abs());
        peak.get()
    }
}

/// Right-hand sides of the complementarity equations.
#[derive(Clone, Debug)]
pub(super) struct Targets {
    pub(super) xz: IndexVec<StdCol, f64>,
    pub(super) cap: IndexVec<StdCap, f64>,
    pub(super) tau_kappa: f64,
}

/// Solution of the condensed system `A x + S y = primal`, `A^T y - W^-1 x = dual`, where
/// `S` is the factorization shift.
#[derive(Clone, Debug)]
pub(super) struct Condensed {
    pub(super) y: IndexVec<StdRow, f64>,
    pub(super) x: IndexVec<StdCol, f64>,
}

/// Solution of the normal equations for the `d tau` column, fixed for one iteration.
#[derive(Clone, Debug)]
pub(super) struct TauColumn {
    pub(super) y: IndexVec<StdRow, f64>,
    pub(super) x: IndexVec<StdCol, f64>,
    pub(super) pivot: f64,
}

/// Search direction together with the split steps and residual reduction chosen for it.
#[derive(Clone, Debug)]
pub(super) struct Search {
    pub(super) dir: Iterate,
    /// Damped primal and dual step lengths.
    pub(super) steps: StepLengths,
    /// Fraction of the linear residuals that a full step removes.
    pub(super) eta: f64,
}

/// Result of one factorization and step computation.
#[derive(Clone, Debug)]
pub(super) enum Progress {
    /// Direction and damped split step lengths.
    Step(Box<Iterate>, StepLengths),
    /// A stop condition fired during factorization or the solves.
    Stopped(StopKind),
    /// No usable direction exists even at the strongest regularization.
    Breakdown,
}
