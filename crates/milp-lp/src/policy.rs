//! Rank-1 flat, immutable solver [`Policy`] with validated value-deriving setters.

use std::num::NonZeroU32;

use milp_core::units::{
    GeOneF64, OpenUnitF64, PositiveFiniteF64, ge_one_f64, open_unit_f64, positive_finite_f64,
};

use crate::error::{Error, PolicyError};

/// Maximum allowed dyadic power-of-two scaling exponent.
pub(crate) const MAX_SCALING_EXP: i8 = 60;

/// Default maximum scaling exponent (`30`).
const DEFAULT_SCALE_MAX_EXP: ScaleExp = ScaleExp(30);

/// Default maximum equilibration passes (`8`).
const DEFAULT_SCALE_MAX_PASSES: NonZeroU32 = NonZeroU32::MIN.saturating_add(7);

/// Default maximum basis updates between full refactorizations (`100`).
const DEFAULT_REFACTOR_MAX_UPDATES: NonZeroU32 = NonZeroU32::MIN.saturating_add(99);

/// Validated non-negative dyadic power-of-two scaling exponent cap in `0..=60`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ScaleExp(i8);

impl ScaleExp {
    /// Zero scaling exponent cap (disables exponent magnitude growth).
    pub const ZERO: Self = Self(0);
    /// Maximum permissible scaling exponent cap (`60`).
    pub const MAX: Self = Self(MAX_SCALING_EXP);

    /// Validates `value` lies in `0..=60`.
    ///
    /// # Errors
    ///
    /// Returns [`PolicyError::ScaleExpOutOfRange`] when `value` lies outside `0..=60`.
    pub const fn new(value: i8) -> Result<Self, PolicyError> {
        if value >= 0 && value <= MAX_SCALING_EXP {
            Ok(Self(value))
        } else {
            Err(PolicyError::ScaleExpOutOfRange)
        }
    }

    /// Returns the wrapped exponent in `0..=60`.
    #[must_use]
    pub const fn get(self) -> i8 {
        self.0
    }
}

/// LP solution method selection replacing overlapping engine and strategy knobs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Method {
    /// Automatic selection based on model structure, warm start, and worker count.
    #[default]
    Auto,
    /// Primal revised simplex method.
    Primal,
    /// Dual revised simplex method.
    Dual,
    /// Interior-point barrier method with crossover.
    Barrier,
}

/// Presolve reduction mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PresolveMode {
    /// Skip presolve and solve the original model directly.
    Off,
    /// Apply standard exact-recoverable presolve reductions.
    #[default]
    Standard,
}

/// Matrix equilibration scaling mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScalingMode {
    /// Use identity scaling (all exponents zero).
    Off,
    /// Apply bounded damped Ruiz/geometric dyadic equilibration.
    #[default]
    Equilibrate,
}

/// Simplex pricing rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PricingMode {
    /// Steepest-edge pricing.
    #[default]
    SteepestEdge,
    /// Approximate steepest-edge (Devex) pricing.
    Devex,
    /// Standard Dantzig pricing.
    Dantzig,
}

/// Flat validated configuration governing scaling, factorization, pricing, and solving.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Policy {
    primal_tol: OpenUnitF64,
    dual_tol: OpenUnitF64,
    pivot_tol: OpenUnitF64,
    zero_tol: OpenUnitF64,
    markowitz_tol: OpenUnitF64,
    growth_limit: GeOneF64,
    min_edge_weight: PositiveFiniteF64,
    scale_max_exp: ScaleExp,
    scale_max_passes: NonZeroU32,
    refactor_max_updates: NonZeroU32,
    refactor_growth_trigger: GeOneF64,
    method: Method,
    presolve: PresolveMode,
    scaling: ScalingMode,
    pricing: PricingMode,
}

macro_rules! tol_accessor {
    ($get:ident, $set:ident, $field:ident, $doc:literal, $err:expr) => {
        #[doc = $doc]
        #[must_use]
        pub const fn $get(&self) -> f64 {
            self.$field.get()
        }

        /// Returns a copy with this validated tolerance updated.
        ///
        /// # Errors
        ///
        /// Returns [`Error::InvalidPolicy`] when `value` is out of range.
        pub fn $set(mut self, value: f64) -> Result<Self, Error> {
            self.$field = OpenUnitF64::new(value).map_err(|_| Error::InvalidPolicy($err))?;
            Ok(self)
        }
    };
}

impl Policy {
    /// Returns the default validated policy.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    tol_accessor!(
        primal_tol,
        with_primal_tol,
        primal_tol,
        "Primal feasibility tolerance in `(0, 1)`.",
        PolicyError::InvalidPrimalTol
    );
    tol_accessor!(
        dual_tol,
        with_dual_tol,
        dual_tol,
        "Dual feasibility tolerance in `(0, 1)`.",
        PolicyError::InvalidDualTol
    );
    tol_accessor!(
        pivot_tol,
        with_pivot_tol,
        pivot_tol,
        "Minimum acceptable pivot magnitude tolerance in `(0, 1)`.",
        PolicyError::InvalidPivotTol
    );
    tol_accessor!(
        zero_tol,
        with_zero_tol,
        zero_tol,
        "Absolute zero-snap threshold in `(0, 1)`.",
        PolicyError::InvalidZeroTol
    );
    tol_accessor!(
        markowitz_tol,
        with_markowitz_tol,
        markowitz_tol,
        "Markowitz threshold factor in `(0, 1)`.",
        PolicyError::InvalidMarkowitzTol
    );

    /// Infallibly sets `dual_tol` from a pre-validated [`OpenUnitF64`].
    #[must_use]
    pub(crate) const fn with_dual_tol_checked(mut self, value: OpenUnitF64) -> Self {
        self.dual_tol = value;
        self
    }

    /// Infallibly sets `markowitz_tol` from a pre-validated [`OpenUnitF64`].
    #[must_use]
    pub(crate) const fn with_markowitz_tol_checked(mut self, value: OpenUnitF64) -> Self {
        self.markowitz_tol = value;
        self
    }

    /// Maximum tolerated LU growth factor in `[1, +inf)`.
    #[must_use]
    pub const fn growth_limit(&self) -> f64 {
        self.growth_limit.get()
    }
    /// Minimum edge-weight floor in `(0, +inf)`.
    #[must_use]
    pub const fn min_edge_weight(&self) -> f64 {
        self.min_edge_weight.get()
    }
    /// Maximum absolute power-of-two scaling exponent (`0..=60`).
    #[must_use]
    pub const fn scale_max_exp(&self) -> ScaleExp {
        self.scale_max_exp
    }
    /// Maximum number of equilibration passes (`> 0`).
    #[must_use]
    pub const fn scale_max_passes(&self) -> NonZeroU32 {
        self.scale_max_passes
    }
    /// Maximum basis updates permitted between full refactorizations (`> 0`).
    #[must_use]
    pub const fn refactor_max_updates(&self) -> NonZeroU32 {
        self.refactor_max_updates
    }
    /// Factor growth ratio triggering an early refactorization in `[1, +inf)`.
    #[must_use]
    pub const fn refactor_growth_trigger(&self) -> f64 {
        self.refactor_growth_trigger.get()
    }
    /// Selected LP solution method.
    #[must_use]
    pub const fn method(&self) -> Method {
        self.method
    }
    /// Presolve mode.
    #[must_use]
    pub const fn presolve(&self) -> PresolveMode {
        self.presolve
    }
    /// Equilibration scaling mode.
    #[must_use]
    pub const fn scaling(&self) -> ScalingMode {
        self.scaling
    }
    /// Pricing mode.
    #[must_use]
    pub const fn pricing(&self) -> PricingMode {
        self.pricing
    }

    /// Sets `growth_limit` in `[1, +inf)`.
    /// # Errors
    /// Returns [`Error::InvalidPolicy`] if `value` is outside `[1, +inf)`.
    pub fn with_growth_limit(mut self, value: f64) -> Result<Self, Error> {
        self.growth_limit = GeOneF64::new(value)
            .map_err(|_| Error::InvalidPolicy(PolicyError::InvalidGrowthLimit))?;
        Ok(self)
    }

    /// Sets `min_edge_weight` in `(0, +inf)`.
    /// # Errors
    /// Returns [`Error::InvalidPolicy`] if `value` is outside `(0, +inf)`.
    pub fn with_min_edge_weight(mut self, value: f64) -> Result<Self, Error> {
        self.min_edge_weight = PositiveFiniteF64::new(value)
            .map_err(|_| Error::InvalidPolicy(PolicyError::InvalidMinEdgeWeight))?;
        Ok(self)
    }

    /// Sets `scale_max_exp` in `0..=60`.
    /// # Errors
    /// Returns [`Error::InvalidPolicy`] if `value` is outside `0..=60`.
    pub fn with_scale_max_exp(mut self, value: i8) -> Result<Self, Error> {
        self.scale_max_exp = ScaleExp::new(value)?;
        Ok(self)
    }

    /// Sets `scale_max_passes` (`> 0`).
    /// # Errors
    /// Returns [`Error::InvalidPolicy`] if `value == 0`.
    pub fn with_scale_max_passes(mut self, value: u32) -> Result<Self, Error> {
        self.scale_max_passes =
            NonZeroU32::new(value).ok_or(Error::InvalidPolicy(PolicyError::ZeroScalePasses))?;
        Ok(self)
    }

    /// Sets `refactor_max_updates` (`> 0`).
    /// # Errors
    /// Returns [`Error::InvalidPolicy`] if `value == 0`.
    pub fn with_refactor_max_updates(mut self, value: u32) -> Result<Self, Error> {
        self.refactor_max_updates =
            NonZeroU32::new(value).ok_or(Error::InvalidPolicy(PolicyError::ZeroRefactorUpdates))?;
        Ok(self)
    }

    /// Sets `refactor_growth_trigger` in `[1, +inf)`.
    /// # Errors
    /// Returns [`Error::InvalidPolicy`] if `value` is outside `[1, +inf)`.
    pub fn with_refactor_growth_trigger(mut self, value: f64) -> Result<Self, Error> {
        self.refactor_growth_trigger = GeOneF64::new(value)
            .map_err(|_| Error::InvalidPolicy(PolicyError::InvalidRefactorGrowthTrigger))?;
        Ok(self)
    }

    /// Sets `method`.
    #[must_use]
    pub const fn with_method(mut self, method: Method) -> Self {
        self.method = method;
        self
    }
    /// Sets `presolve`.
    #[must_use]
    pub const fn with_presolve(mut self, presolve: PresolveMode) -> Self {
        self.presolve = presolve;
        self
    }
    /// Sets `scaling`.
    #[must_use]
    pub const fn with_scaling(mut self, scaling: ScalingMode) -> Self {
        self.scaling = scaling;
        self
    }
    /// Sets `pricing`.
    #[must_use]
    pub const fn with_pricing(mut self, pricing: PricingMode) -> Self {
        self.pricing = pricing;
        self
    }
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            primal_tol: open_unit_f64!(1e-7),
            dual_tol: open_unit_f64!(1e-7),
            pivot_tol: open_unit_f64!(1e-9),
            zero_tol: open_unit_f64!(1e-12),
            markowitz_tol: open_unit_f64!(0.1),
            growth_limit: ge_one_f64!(1e6),
            min_edge_weight: positive_finite_f64!(1e-6),
            scale_max_exp: DEFAULT_SCALE_MAX_EXP,
            scale_max_passes: DEFAULT_SCALE_MAX_PASSES,
            refactor_max_updates: DEFAULT_REFACTOR_MAX_UPDATES,
            refactor_growth_trigger: ge_one_f64!(1e4),
            method: Method::Auto,
            presolve: PresolveMode::Standard,
            scaling: ScalingMode::Equilibrate,
            pricing: PricingMode::SteepestEdge,
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::units::open_unit_f64;

    use super::{Method, Policy, PresolveMode, PricingMode, ScaleExp, ScalingMode};
    use crate::error::Error;

    #[test]
    fn policy_defaults_and_valid_setters() {
        let base = Policy::new();
        assert_eq!(base.method(), Method::Auto);
        assert_eq!(base.presolve(), PresolveMode::Standard);
        assert_eq!(base.scaling(), ScalingMode::Equilibrate);
        assert_eq!(base.pricing(), PricingMode::SteepestEdge);
        assert_eq!(ScaleExp::ZERO.get(), 0);
        assert_eq!(ScaleExp::MAX.get(), 60);
        assert!(base.primal_tol() > 0.0 && base.primal_tol() < 1.0);
        assert!(base.dual_tol() > 0.0 && base.dual_tol() < 1.0);
        assert!(base.growth_limit() >= 1.0);
        assert!(base.min_edge_weight() > 0.0);

        let updated = base
            .with_primal_tol(1e-8)
            .and_then(|p| p.with_dual_tol(1e-8))
            .and_then(|p| p.with_pivot_tol(1e-10))
            .and_then(|p| p.with_zero_tol(1e-13))
            .and_then(|p| p.with_markowitz_tol(0.25))
            .and_then(|p| p.with_growth_limit(1e5))
            .and_then(|p| p.with_min_edge_weight(1e-5))
            .and_then(|p| p.with_scale_max_exp(20_i8))
            .and_then(|p| p.with_scale_max_passes(4))
            .map(|p| {
                p.with_dual_tol_checked(open_unit_f64!(1e-9))
                    .with_markowitz_tol_checked(open_unit_f64!(0.2))
                    .with_method(Method::Dual)
                    .with_presolve(PresolveMode::Off)
                    .with_scaling(ScalingMode::Off)
                    .with_pricing(PricingMode::Dantzig)
            });
        let Ok(updated) = updated else {
            panic!("valid policy setters must succeed");
        };
        assert_eq!(updated.method(), Method::Dual);
        assert_eq!(updated.presolve(), PresolveMode::Off);
        assert_eq!(updated.scaling(), ScalingMode::Off);
        assert_eq!(updated.pricing(), PricingMode::Dantzig);
        assert_eq!(updated.scale_max_exp().get(), 20);
        assert_eq!(updated.scale_max_passes().get(), 4);
        assert!(updated.dual_tol().total_cmp(&1e-9).is_eq());
        assert!(updated.markowitz_tol().total_cmp(&0.2).is_eq());
    }

    #[test]
    fn policy_rejects_invalid_values() {
        let base = Policy::new();
        assert!(matches!(
            base.with_primal_tol(0.0),
            Err(Error::InvalidPolicy(_))
        ));
        assert!(matches!(
            base.with_primal_tol(1.0),
            Err(Error::InvalidPolicy(_))
        ));
        assert!(matches!(
            base.with_dual_tol(f64::NAN),
            Err(Error::InvalidPolicy(_))
        ));
        assert!(matches!(
            base.with_pivot_tol(-1e-9),
            Err(Error::InvalidPolicy(_))
        ));
        assert!(matches!(
            base.with_zero_tol(1.5),
            Err(Error::InvalidPolicy(_))
        ));
        assert!(matches!(
            base.with_markowitz_tol(0.0),
            Err(Error::InvalidPolicy(_))
        ));
        assert!(matches!(
            base.with_growth_limit(0.5),
            Err(Error::InvalidPolicy(_))
        ));
        assert!(matches!(
            base.with_min_edge_weight(0.0),
            Err(Error::InvalidPolicy(_))
        ));
        assert!(matches!(
            base.with_scale_max_exp(-1_i8),
            Err(Error::InvalidPolicy(_))
        ));
        assert!(matches!(
            base.with_scale_max_exp(61_i8),
            Err(Error::InvalidPolicy(_))
        ));
        assert!(matches!(
            base.with_scale_max_passes(0),
            Err(Error::InvalidPolicy(_))
        ));
        assert!(matches!(
            base.with_refactor_max_updates(0),
            Err(Error::InvalidPolicy(_))
        ));
        assert!(matches!(
            base.with_refactor_growth_trigger(0.9),
            Err(Error::InvalidPolicy(_))
        ));
    }
}
