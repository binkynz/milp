//! Shared Tier-0 barrier solution handoff and outcome types consumed by both
//! `barrier` and `simplex::crossover` without lateral Rank-3 coupling.

use milp_core::index::IndexVec;

use super::{Col, Error, LpCol, LpRow, Stage, StopKind};

fn canonical_zero(v: f64) -> f64 {
    if v.total_cmp(&-0.0).is_eq() { 0.0 } else { v }
}

fn require_nonneg_finite(v: f64) -> Result<f64, Error> {
    let v = canonical_zero(v);
    if v.is_finite() && v.total_cmp(&0.0).is_ge() {
        Ok(v)
    } else {
        Err(Error::NumericalFailure {
            stage: Stage::Barrier,
        })
    }
}

fn all_finite(vals: &[f64]) -> bool {
    vals.iter().all(|v| v.is_finite())
}

fn eq_f64_slice(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.total_cmp(y).is_eq())
}

fn eq_ray_hint<K: PartialEq>(a: Option<&[(K, f64)]>, b: Option<&[(K, f64)]>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(va), Some(vb)) => {
            va.len() == vb.len()
                && va
                    .iter()
                    .zip(vb)
                    .all(|((ka, xa), (kb, xb))| ka == kb && xa.total_cmp(xb).is_eq())
        }
        (Some(_), None) | (None, Some(_)) => false,
    }
}

/// Converged interior-point iterate expressed directly in [`crate::lp::ScaledLp`] extended
/// `(Col, LpRow)` space with minimization-oriented dual multipliers and reduced costs.
///
/// Structural columns occupy `0..var_count` and logical row slacks occupy
/// `var_count..var_count + row_count`, satisfying `A x_s - x_l ≈ 0` and
/// `rc ≈ c - [A, -I]^T y` (`rc_l ≈ y`).
#[derive(Clone, Debug)]
pub struct BarrierPoint {
    primal: IndexVec<Col, f64>,
    dual: IndexVec<LpRow, f64>,
    reduced_costs: IndexVec<Col, f64>,
    primal_residual: f64,
    dual_residual: f64,
    gap_residual: f64,
}

impl BarrierPoint {
    /// Constructs a validated [`BarrierPoint`], rejecting dimension mismatches, non-finite
    /// vector entries, and negative or non-finite residuals.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if vector lengths are incompatible or
    /// [`Error::NumericalFailure`] with [`Stage::Barrier`] if any value is non-finite or any
    /// residual is negative.
    pub fn new(
        primal: IndexVec<Col, f64>,
        dual: IndexVec<LpRow, f64>,
        reduced_costs: IndexVec<Col, f64>,
        primal_residual: f64,
        dual_residual: f64,
        gap_residual: f64,
    ) -> Result<Self, Error> {
        if primal.len() != reduced_costs.len() || primal.len() < dual.len() {
            return Err(Error::DimensionMismatch);
        }
        if !all_finite(primal.as_slice())
            || !all_finite(dual.as_slice())
            || !all_finite(reduced_costs.as_slice())
        {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }
        Ok(Self {
            primal,
            dual,
            reduced_costs,
            primal_residual: require_nonneg_finite(primal_residual)?,
            dual_residual: require_nonneg_finite(dual_residual)?,
            gap_residual: require_nonneg_finite(gap_residual)?,
        })
    }

    /// Extended primal vector (`structural` followed by `logical`) in `ScaledLp` space.
    #[must_use]
    pub const fn primal(&self) -> &IndexVec<Col, f64> {
        &self.primal
    }

    /// Minimization-oriented dual row multipliers in `ScaledLp` space.
    #[must_use]
    pub const fn dual(&self) -> &IndexVec<LpRow, f64> {
        &self.dual
    }

    /// Minimization-oriented reduced costs (`c - [A, -I]^T y`) in `ScaledLp` space.
    #[must_use]
    pub const fn reduced_costs(&self) -> &IndexVec<Col, f64> {
        &self.reduced_costs
    }

    /// Relative primal feasibility residual measured in `ScaledLp` space.
    #[must_use]
    pub const fn primal_residual(&self) -> f64 {
        self.primal_residual
    }

    /// Relative dual feasibility residual measured in `ScaledLp` space.
    #[must_use]
    pub const fn dual_residual(&self) -> f64 {
        self.dual_residual
    }

    /// Relative complementarity / duality gap residual.
    #[must_use]
    pub const fn gap_residual(&self) -> f64 {
        self.gap_residual
    }

    /// Number of extended columns (`var_count + row_count`).
    #[must_use]
    pub fn col_count(&self) -> usize {
        self.primal.len()
    }

    /// Number of constraint rows.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.dual.len()
    }
}

impl PartialEq for BarrierPoint {
    fn eq(&self, other: &Self) -> bool {
        eq_f64_slice(self.primal.as_slice(), other.primal.as_slice())
            && eq_f64_slice(self.dual.as_slice(), other.dual.as_slice())
            && eq_f64_slice(
                self.reduced_costs.as_slice(),
                other.reduced_costs.as_slice(),
            )
            && self
                .primal_residual
                .total_cmp(&other.primal_residual)
                .is_eq()
            && self.dual_residual.total_cmp(&other.dual_residual).is_eq()
            && self.gap_residual.total_cmp(&other.gap_residual).is_eq()
    }
}

/// Result returned by the Rank-3 interior-point barrier solver.
#[derive(Clone, Debug)]
pub enum BarrierOutcome {
    /// Converged interior-point primal/dual solution ready for crossover and exact verification.
    Converged(BarrierPoint),
    /// Problem appears primal-infeasible; optional sparse dual-ray hint in row space.
    PrimalInfeasible {
        /// Sparse `(row, multiplier)` hint oriented for Farkas verification, if available.
        ray_hint: Option<Vec<(LpRow, f64)>>,
    },
    /// Problem appears dual-infeasible (primal-unbounded); optional sparse primal-ray hint.
    DualInfeasible {
        /// Sparse `(col, direction)` recession-ray hint in structural space, if available.
        ray_hint: Option<Vec<(LpCol, f64)>>,
    },
    /// Execution halted early due to a cooperative limit, cutoff, or cancellation.
    Stopped(StopKind),
    /// Numerical breakdown or iteration limit prevented reliable convergence in `stage`.
    Breakdown(Stage),
}

impl PartialEq for BarrierOutcome {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Converged(a), Self::Converged(b)) => a == b,
            (Self::PrimalInfeasible { ray_hint: a }, Self::PrimalInfeasible { ray_hint: b }) => {
                eq_ray_hint(a.as_deref(), b.as_deref())
            }
            (Self::DualInfeasible { ray_hint: a }, Self::DualInfeasible { ray_hint: b }) => {
                eq_ray_hint(a.as_deref(), b.as_deref())
            }
            (Self::Stopped(a), Self::Stopped(b)) => a == b,
            (Self::Breakdown(a), Self::Breakdown(b)) => a == b,
            (
                Self::Converged(_)
                | Self::PrimalInfeasible { .. }
                | Self::DualInfeasible { .. }
                | Self::Stopped(_)
                | Self::Breakdown(_),
                _,
            ) => false,
        }
    }
}
