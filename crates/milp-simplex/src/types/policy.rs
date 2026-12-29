//! Flat, immutable solver [`Policy`] with validated value-deriving setters.

use milp_core::units::{GeOneF64, OpenUnitF64, PositiveFiniteF64};

use super::error::{Error, PolicyError};

/// Maximum allowed dyadic power-of-two scaling exponent.
#[expect(
    clippy::redundant_pub_crate,
    reason = "private module cannot use pub under unreachable_pub"
)]
pub(crate) const MAX_SCALING_EXP: i8 = 60;

/// Simplex algorithm variant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EngineKind {
    /// Primal simplex.
    Primal,
    /// Dual simplex.
    Dual,
    /// Automatic selection based on model structure and starting status.
    #[default]
    Auto,
}

/// High-level LP solution strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SolveStrategy {
    /// Simplex method.
    #[default]
    Simplex,
    /// Interior-point barrier method with crossover.
    Barrier,
    /// Automatic strategy selection.
    Auto,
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
    scale_max_exp: i8,
    scale_max_passes: u32,
    refactor_max_updates: u32,
    refactor_growth_trigger: GeOneF64,
    engine: EngineKind,
    strategy: SolveStrategy,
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
    /// Validated positive-finite minimum edge-weight floor.
    #[must_use]
    pub const fn min_edge_weight_checked(&self) -> PositiveFiniteF64 {
        self.min_edge_weight
    }
    /// Maximum absolute power-of-two scaling exponent (`0..=MAX_SCALING_EXP`).
    #[must_use]
    pub const fn scale_max_exp(&self) -> i8 {
        self.scale_max_exp
    }
    /// Maximum number of equilibration passes.
    #[must_use]
    pub const fn scale_max_passes(&self) -> u32 {
        self.scale_max_passes
    }
    /// Maximum basis updates permitted between full refactorizations.
    #[must_use]
    pub const fn refactor_max_updates(&self) -> u32 {
        self.refactor_max_updates
    }
    /// Factor growth ratio triggering an early refactorization in `[1, +inf)`.
    #[must_use]
    pub const fn refactor_growth_trigger(&self) -> f64 {
        self.refactor_growth_trigger.get()
    }
    /// Simplex engine variant.
    #[must_use]
    pub const fn engine(&self) -> EngineKind {
        self.engine
    }
    /// High-level solve strategy.
    #[must_use]
    pub const fn strategy(&self) -> SolveStrategy {
        self.strategy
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

    /// Sets `scale_max_exp` in `0..=MAX_SCALING_EXP`.
    /// # Errors
    /// Returns [`Error::InvalidPolicy`] if `value` is outside `0..=MAX_SCALING_EXP`.
    pub fn with_scale_max_exp(mut self, value: i8) -> Result<Self, Error> {
        if !(0..=MAX_SCALING_EXP).contains(&value) {
            return Err(Error::InvalidPolicy(PolicyError::ScaleExpOutOfRange));
        }
        self.scale_max_exp = value;
        Ok(self)
    }

    /// Sets `scale_max_passes`.
    #[must_use]
    pub const fn with_scale_max_passes(mut self, value: u32) -> Self {
        self.scale_max_passes = value;
        self
    }

    /// Sets `refactor_max_updates` (`> 0`).
    /// # Errors
    /// Returns [`Error::InvalidPolicy`] if `value == 0`.
    pub fn with_refactor_max_updates(mut self, value: u32) -> Result<Self, Error> {
        if value == 0 {
            return Err(Error::InvalidPolicy(PolicyError::ZeroRefactorUpdates));
        }
        self.refactor_max_updates = value;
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

    /// Sets `engine`.
    #[must_use]
    pub const fn with_engine(mut self, engine: EngineKind) -> Self {
        self.engine = engine;
        self
    }
    /// Sets `strategy`.
    #[must_use]
    pub const fn with_strategy(mut self, strategy: SolveStrategy) -> Self {
        self.strategy = strategy;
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
        const DEFAULT_PRIMAL_TOL: OpenUnitF64 = match OpenUnitF64::new(1e-7) {
            Ok(x) => x,
            Err(_) => panic!("out of range"),
        };
        const DEFAULT_DUAL_TOL: OpenUnitF64 = match OpenUnitF64::new(1e-7) {
            Ok(x) => x,
            Err(_) => panic!("out of range"),
        };
        const DEFAULT_PIVOT_TOL: OpenUnitF64 = match OpenUnitF64::new(1e-9) {
            Ok(x) => x,
            Err(_) => panic!("out of range"),
        };
        const DEFAULT_ZERO_TOL: OpenUnitF64 = match OpenUnitF64::new(1e-12) {
            Ok(x) => x,
            Err(_) => panic!("out of range"),
        };
        const DEFAULT_MARKOWITZ_TOL: OpenUnitF64 = match OpenUnitF64::new(0.1) {
            Ok(x) => x,
            Err(_) => panic!("out of range"),
        };
        const DEFAULT_MIN_EDGE: PositiveFiniteF64 = match PositiveFiniteF64::new(1e-6) {
            Ok(x) => x,
            Err(_) => panic!("out of range"),
        };
        const DEFAULT_GROWTH_LIMIT: GeOneF64 = match GeOneF64::new(1e6) {
            Ok(x) => x,
            Err(_) => panic!("out of range"),
        };
        const DEFAULT_REFACTOR_GROWTH: GeOneF64 = match GeOneF64::new(1e4) {
            Ok(x) => x,
            Err(_) => panic!("out of range"),
        };
        Self {
            primal_tol: DEFAULT_PRIMAL_TOL,
            dual_tol: DEFAULT_DUAL_TOL,
            pivot_tol: DEFAULT_PIVOT_TOL,
            zero_tol: DEFAULT_ZERO_TOL,
            markowitz_tol: DEFAULT_MARKOWITZ_TOL,
            growth_limit: DEFAULT_GROWTH_LIMIT,
            min_edge_weight: DEFAULT_MIN_EDGE,
            scale_max_exp: 30,
            scale_max_passes: 8,
            refactor_max_updates: 100,
            refactor_growth_trigger: DEFAULT_REFACTOR_GROWTH,
            engine: EngineKind::Auto,
            strategy: SolveStrategy::Simplex,
            presolve: PresolveMode::Standard,
            scaling: ScalingMode::Equilibrate,
            pricing: PricingMode::SteepestEdge,
        }
    }
}
