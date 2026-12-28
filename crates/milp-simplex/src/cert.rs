//! Exact residual verification and certificates over 384-bit [`Value`] rationals with
//! seamless arbitrary-precision [`milp_exact::Rational`] escalation under `feature = "bigint"`.
//!
//! Every certificate type verifies its proof completely in exact arithmetic during
//! construction, using the active model or working view exact `i64` coefficients and
//! bounds:
//!
//! - [`OptimalityCertificate`]: exact primal feasibility, bound-aware dual feasibility,
//!   and zero duality gap (`c^T x == d(y)`).
//! - [`FarkasCertificate`]: exact dual ray `y` with `r = -A^T y` proving a strictly
//!   positive contradiction margin `0 >= margin > 0`.
//! - [`UnboundedRayCertificate`]: self-contained exact feasible base point plus recession
//!   direction `d` satisfying all unboundedness conditions and strictly improving objective
//!   rate.

#[cfg(feature = "bigint")]
mod bigint;
mod value;
mod verify;

use milp_core::index::IndexVec;
use milp_exact::value::Value;

#[expect(
    clippy::module_name_repetitions,
    reason = "canonical certificate scalar exported at cert::CertValue"
)]
pub use self::value::CertValue;
use self::verify::ExactView;

/// Lifts a dense vector of 384-bit [`Value`] scalars into [`CertValue::Small`].
pub(crate) fn lift_vec<K: milp_core::index::Key>(
    values: &IndexVec<K, Value>,
) -> Result<IndexVec<K, CertValue>, Error> {
    self::value::lift_vec(values)
}

/// Lifts sparse `(key, Value)` pairs into `(key, CertValue::Small)`.
pub(crate) fn lift_pairs<K: Copy>(pairs: &[(K, Value)]) -> Vec<(K, CertValue)> {
    self::value::lift_pairs(pairs)
}
use crate::engine::bound::WorkingView;
use crate::error::{CertFailure, Error};
use crate::model::Model;
pub use crate::model::{exact_objective, exact_primal_activity, exact_reduced_cost};
use crate::slot::{LpCol, LpRow};

/// Exact primal, dual, and duality-gap residual summary for a `(primal, dual)` pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactResiduals {
    /// Maximum exact bound violation across all variables and rows (`>= 0`).
    pub max_primal_violation: CertValue,
    /// Maximum exact sign violation across dual multipliers and reduced costs (`>= 0`).
    pub max_dual_violation: CertValue,
    /// Exact minimization-sense gap `primal_obj_min - dual_obj_min`.
    pub duality_gap: CertValue,
}

impl ExactResiduals {
    /// Returns `true` when every variable and row bound holds exactly.
    #[must_use]
    pub fn is_primal_feasible(&self) -> bool {
        self.max_primal_violation.is_zero()
    }

    /// Returns `true` when every dual sign condition holds exactly.
    #[must_use]
    pub fn is_dual_feasible(&self) -> bool {
        self.max_dual_violation.is_zero()
    }

    /// Returns `true` when primal/dual feasibility and zero duality gap all hold exactly.
    #[must_use]
    pub fn is_optimal(&self) -> bool {
        self.is_primal_feasible() && self.is_dual_feasible() && self.duality_gap.is_zero()
    }
}

/// Computes exact primal violation, dual violation, and minimization-sense duality gap
/// against `model`, trying fast 384-bit [`Value`] arithmetic first and escalating to
/// exact [`milp_exact::Rational`] when enabled and needed.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on length mismatch, or
/// [`Error::ExactOverflow`] on 384-bit overflow when `bigint` is disabled.
pub fn exact_residuals(
    model: &Model,
    primal: &IndexVec<LpCol, Value>,
    dual: &IndexVec<LpRow, Value>,
) -> Result<ExactResiduals, Error> {
    exact_residuals_view(WorkingView::from_model(model), primal, dual)
}

/// Computes exact residuals for 384-bit vectors against `view`, escalating to exact
/// `Rational` under `feature = "bigint"` on overflow.
pub(crate) fn exact_residuals_view(
    view: WorkingView<'_>,
    primal: &IndexVec<LpCol, Value>,
    dual: &IndexVec<LpRow, Value>,
) -> Result<ExactResiduals, Error> {
    match ExactView(view).residuals_value(primal, dual) {
        Ok(res) => Ok(res),
        #[cfg(feature = "bigint")]
        Err(Error::ExactOverflow) => {
            let p_cert = lift_vec(primal)?;
            let d_cert = lift_vec(dual)?;
            bigint::exact_residuals_view(view, &p_cert, &d_cert)
        }
        Err(err) => Err(err),
    }
}

/// Exact proof of global optimality for an `i64` LP model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimalityCertificate {
    primal: IndexVec<LpCol, CertValue>,
    dual: IndexVec<LpRow, CertValue>,
    objective: CertValue,
}

impl OptimalityCertificate {
    /// Verifies exact optimality for 384-bit vectors against `model`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::InvalidCertificate`], or
    /// [`Error::ExactOverflow`].
    #[expect(
        clippy::needless_pass_by_value,
        reason = "preserves public OptimalityCertificate::verify signature"
    )]
    pub fn verify(
        model: &Model,
        primal: IndexVec<LpCol, Value>,
        dual: IndexVec<LpRow, Value>,
    ) -> Result<OptimalityCertificate, Error> {
        Self::verify_view_exact(
            WorkingView::from_model(model),
            lift_vec(&primal)?,
            lift_vec(&dual)?,
        )
    }

    /// Verifies exact optimality for [`CertValue`] vectors against `model`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::InvalidCertificate`], or
    /// [`Error::ExactOverflow`].
    pub fn verify_exact(
        model: &Model,
        primal: IndexVec<LpCol, CertValue>,
        dual: IndexVec<LpRow, CertValue>,
    ) -> Result<OptimalityCertificate, Error> {
        Self::verify_view_exact(WorkingView::from_model(model), primal, dual)
    }

    /// Verifies optimality against the active working bounds of `view`.
    pub(crate) fn verify_view_exact(
        view: WorkingView<'_>,
        primal: IndexVec<LpCol, CertValue>,
        dual: IndexVec<LpRow, CertValue>,
    ) -> Result<OptimalityCertificate, Error> {
        let exact = ExactView(view);
        let residuals = exact.residuals_exact(&primal, &dual)?;
        if !residuals.is_primal_feasible() {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::PrimalInfeasible,
            });
        }
        if !residuals.is_dual_feasible() {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::DualInfeasible,
            });
        }
        if !residuals.duality_gap.is_zero() {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::NonzeroDualityGap,
            });
        }
        let objective = exact.objective_exact(&primal)?;
        Ok(OptimalityCertificate {
            primal,
            dual,
            objective,
        })
    }

    /// Re-verifies this certificate against `model`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCertificate`] or [`Error::DimensionMismatch`] if invalid.
    pub fn reverify(&self, model: &Model) -> Result<(), Error> {
        self.reverify_view(WorkingView::from_model(model))
    }

    /// Re-verifies this certificate against the active working bounds of `view`.
    pub(crate) fn reverify_view(&self, view: WorkingView<'_>) -> Result<(), Error> {
        let exact = ExactView(view);
        let residuals = exact.residuals_exact(&self.primal, &self.dual)?;
        if !residuals.is_optimal() {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::OptimalityMismatch,
            });
        }
        if exact.objective_exact(&self.primal)? != self.objective {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::ObjectiveMismatch,
            });
        }
        Ok(())
    }

    /// Returns the certified exact primal solution vector.
    #[must_use]
    pub const fn primal(&self) -> &IndexVec<LpCol, CertValue> {
        &self.primal
    }

    /// Returns the certified exact dual multiplier vector.
    #[must_use]
    pub const fn dual(&self) -> &IndexVec<LpRow, CertValue> {
        &self.dual
    }

    /// Returns the certified exact objective value in the model's original sense.
    #[must_use]
    pub fn objective(&self) -> CertValue {
        self.objective.clone()
    }
}

/// Exact Farkas dual-ray proof that an `i64` LP model is infeasible.
///
/// With nonzero multipliers `y` and `r = -A^T y`, every feasible `(x, s = A x)` satisfies
/// `0 = y^T s + r^T x >= margin`. A strictly positive `margin` proves infeasibility.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasCertificate {
    multipliers: Vec<(LpRow, CertValue)>,
    margin: CertValue,
}

impl FarkasCertificate {
    /// Verifies that sparse 384-bit dual multipliers `multipliers` yield a positive margin.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::DuplicateEntry`],
    /// [`Error::InvalidCertificate`], or [`Error::ExactOverflow`].
    pub fn verify(
        model: &Model,
        multipliers: &[(LpRow, Value)],
    ) -> Result<FarkasCertificate, Error> {
        let lifted = lift_pairs(multipliers);
        Self::verify_view_exact(WorkingView::from_model(model), &lifted)
    }

    /// Verifies sparse [`CertValue`] dual multipliers against `model`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::DuplicateEntry`],
    /// [`Error::InvalidCertificate`], or [`Error::ExactOverflow`].
    pub fn verify_exact(
        model: &Model,
        multipliers: &[(LpRow, CertValue)],
    ) -> Result<FarkasCertificate, Error> {
        Self::verify_view_exact(WorkingView::from_model(model), multipliers)
    }

    /// Verifies Farkas multipliers against the active working bounds of `view`.
    pub(crate) fn verify_view_exact(
        view: WorkingView<'_>,
        multipliers: &[(LpRow, CertValue)],
    ) -> Result<FarkasCertificate, Error> {
        let (canonical, margin) = ExactView(view).check_farkas_exact(multipliers)?;
        Ok(FarkasCertificate {
            multipliers: canonical,
            margin,
        })
    }

    /// Re-verifies this Farkas certificate against `model`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCertificate`] if verification fails.
    pub fn reverify(&self, model: &Model) -> Result<(), Error> {
        self.reverify_view(WorkingView::from_model(model))
    }

    /// Re-verifies this Farkas certificate against the active working bounds of `view`.
    pub(crate) fn reverify_view(&self, view: WorkingView<'_>) -> Result<(), Error> {
        let (_, margin) = ExactView(view).check_farkas_exact(&self.multipliers)?;
        if margin != self.margin {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::FarkasMarginMismatch,
            });
        }
        Ok(())
    }

    /// Converts this certificate into [`milp_core::proof::Farkas`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCertificate`] with [`CertFailure::BridgeConversion`] if
    /// canonical invariants fail.
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    pub fn try_into_core_farkas(&self) -> Result<milp_core::proof::Farkas, Error> {
        use milp_core::coord::OrigRow;

        let converted = self
            .multipliers
            .iter()
            .map(|(row, val)| (OrigRow::new(row.get()), val.to_rational()))
            .collect();
        milp_core::proof::Farkas::new(converted).map_err(|_| Error::InvalidCertificate {
            reason: CertFailure::BridgeConversion,
        })
    }

    /// Returns the nonzero multipliers in ascending row order.
    #[must_use]
    pub fn multipliers(&self) -> &[(LpRow, CertValue)] {
        &self.multipliers
    }

    /// Returns the strictly positive exact contradiction margin.
    #[must_use]
    pub fn margin(&self) -> CertValue {
        self.margin.clone()
    }
}

/// Self-contained exact proof that an `i64` LP model is unbounded in its optimization direction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnboundedRayCertificate {
    base_primal: IndexVec<LpCol, CertValue>,
    direction: Vec<(LpCol, CertValue)>,
    obj_rate: CertValue,
}

impl UnboundedRayCertificate {
    /// Verifies that 384-bit `base_primal` is feasible and `direction` is an improving ray.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::DuplicateEntry`],
    /// [`Error::InvalidCertificate`], or [`Error::ExactOverflow`].
    pub fn verify(
        model: &Model,
        base_primal: &IndexVec<LpCol, Value>,
        direction: &[(LpCol, Value)],
    ) -> Result<UnboundedRayCertificate, Error> {
        let base = lift_vec(base_primal)?;
        let dir = lift_pairs(direction);
        Self::verify_view_exact(WorkingView::from_model(model), &base, &dir)
    }

    /// Verifies [`CertValue`] base point and recession direction against `model`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::DuplicateEntry`],
    /// [`Error::InvalidCertificate`], or [`Error::ExactOverflow`].
    pub fn verify_exact(
        model: &Model,
        base_primal: &IndexVec<LpCol, CertValue>,
        direction: &[(LpCol, CertValue)],
    ) -> Result<UnboundedRayCertificate, Error> {
        Self::verify_view_exact(WorkingView::from_model(model), base_primal, direction)
    }

    /// Verifies a feasible base point and improving ray against the active working view.
    pub(crate) fn verify_view_exact(
        view: WorkingView<'_>,
        base_primal: &IndexVec<LpCol, CertValue>,
        direction: &[(LpCol, CertValue)],
    ) -> Result<UnboundedRayCertificate, Error> {
        let (canonical, obj_rate) =
            ExactView(view).check_unbounded_exact(base_primal, direction)?;
        Ok(UnboundedRayCertificate {
            base_primal: base_primal.clone(),
            direction: canonical,
            obj_rate,
        })
    }

    /// Re-verifies both the stored base point and recession direction against `model`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCertificate`] if verification fails.
    pub fn reverify(&self, model: &Model) -> Result<(), Error> {
        self.reverify_view(WorkingView::from_model(model))
    }

    /// Re-verifies both the stored base point and recession direction against `view`.
    pub(crate) fn reverify_view(&self, view: WorkingView<'_>) -> Result<(), Error> {
        let (_, obj_rate) =
            ExactView(view).check_unbounded_exact(&self.base_primal, &self.direction)?;
        if obj_rate != self.obj_rate {
            return Err(Error::InvalidCertificate {
                reason: CertFailure::RayRateMismatch,
            });
        }
        Ok(())
    }

    /// Converts the recession direction into [`milp_core::proof::Ray`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCertificate`] with [`CertFailure::BridgeConversion`] if
    /// canonical invariants fail.
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    pub fn try_into_core_ray(&self) -> Result<milp_core::proof::Ray, Error> {
        use milp_core::coord::OrigCol;

        let converted = self
            .direction
            .iter()
            .map(|(col, val)| (OrigCol::new(col.get()), val.to_rational()))
            .collect();
        milp_core::proof::Ray::new(converted).map_err(|_| Error::InvalidCertificate {
            reason: CertFailure::BridgeConversion,
        })
    }

    /// Returns the stored exact feasible base point.
    #[must_use]
    pub const fn base_primal(&self) -> &IndexVec<LpCol, CertValue> {
        &self.base_primal
    }

    /// Returns the nonzero ray components in ascending variable order.
    #[must_use]
    pub fn direction(&self) -> &[(LpCol, CertValue)] {
        &self.direction
    }

    /// Returns the objective slope along the ray in the model's original sense.
    #[must_use]
    pub fn obj_rate(&self) -> CertValue {
        self.obj_rate.clone()
    }
}

#[cfg(test)]
mod tests;
