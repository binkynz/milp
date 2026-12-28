//! Homogeneous self-dual iterate, residual, target, and Newton-step data types.

use milp_core::index::{IndexVec, Key};
use milp_core::units::Peak;
use milp_core::util::f64_min;

use crate::counter::StopKind;
use crate::engine::barrier::standard::{StdCap, StdCol, StdRow};
use crate::error::{Error, Stage};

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
    /// Returns the largest step in `[0, 1]` along `dir` that keeps `self` nonnegative.
    ///
    /// Reports [`Error::NumericalFailure`] when a sign-constrained entry is not finite.
    pub(super) fn max_step(&self, dir: &Iterate) -> Result<f64, Error> {
        let mut step = Self::scalar_step(self.tau, dir.tau, 1.0)?;
        step = Self::scalar_step(self.kappa, dir.kappa, step)?;
        step = Self::table_step(&self.x, &dir.x, step)?;
        step = Self::table_step(&self.z, &dir.z, step)?;
        step = Self::table_step(&self.cap_slack, &dir.cap_slack, step)?;
        Self::table_step(&self.cap_dual, &dir.cap_dual, step)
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

    pub(super) fn advance(&mut self, step: f64, dir: &Iterate) -> Result<(), Error> {
        if self.x.axpy(step, &dir.x).is_err()
            || self.z.axpy(step, &dir.z).is_err()
            || self.cap_slack.axpy(step, &dir.cap_slack).is_err()
            || self.cap_dual.axpy(step, &dir.cap_dual).is_err()
            || self.y.axpy(step, &dir.y).is_err()
        {
            return Err(Error::DimensionMismatch);
        }
        self.tau += step * dir.tau;
        self.kappa += step * dir.kappa;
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

/// Search direction together with the step and residual reduction chosen for it.
#[derive(Clone, Debug)]
pub(super) struct Search {
    pub(super) dir: Iterate,
    /// Damped step length.
    pub(super) step: f64,
    /// Fraction of the linear residuals that a full step removes.
    pub(super) eta: f64,
}

/// Result of one factorization and step computation.
#[derive(Clone, Debug)]
pub(super) enum Progress {
    /// Direction and damped step length.
    Step(Box<Iterate>, f64),
    /// A stop condition fired during factorization or the solves.
    Stopped(StopKind),
    /// No usable direction exists even at the strongest regularization.
    Breakdown,
}
