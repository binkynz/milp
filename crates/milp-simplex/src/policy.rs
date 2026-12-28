//! Parse-don't-validate simplex solver policy, numerical tolerances, and refactor triggers.
//!
//! [`SimplexPolicy`] is valid by construction — tolerances and cross-field ordering
//! (`zero_tol <= pivot_tol < primal_tol` and `zero_tol <= pivot_tol < dual_tol`) are
//! verified once inside [`SimplexPolicyBuilder::build`], and [`RefactorLimits`] carries
//! strictly positive `max_etas` and `max_fill_ratio >= 1.0`.

use core::num::NonZeroU32;

use milp_core::units::{FiniteF64, GeOneF64, finite_f64};
use milp_core::util::f64_max;

use crate::error::{Error, PolicyField};

const DEFAULT_PRIMAL_TOL: FiniteF64 = finite_f64!(1e-7);
const DEFAULT_DUAL_TOL: FiniteF64 = finite_f64!(1e-7);
const DEFAULT_ZERO_TOL: FiniteF64 = finite_f64!(1e-12);
const DEFAULT_PIVOT_TOL: FiniteF64 = finite_f64!(1e-8);
const DEFAULT_MARKOWITZ_TOL: FiniteF64 = finite_f64!(0.1);
const DEFAULT_GROWTH_LIMIT: FiniteF64 = finite_f64!(1e8);
const DEFAULT_MIN_EDGE_WEIGHT: FiniteF64 = finite_f64!(1e-4);
const DEFAULT_MAX_FILL_RATIO: FiniteF64 = finite_f64!(2.0);
const DEFAULT_MAX_ETAS: NonZeroU32 = match NonZeroU32::new(100) {
    Some(nz) => nz,
    None => NonZeroU32::MIN,
};

/// Roundoff allowance on primal feasibility relative to bound magnitude.
const BOUND_ROUNDOFF: f64 = 1e-13;
/// Relative agreement required between two computations of a tableau pivot entry.
const PIVOT_AGREEMENT: f64 = 1e-7;
/// Residual drift multiplier above `max(primal_tol, dual_tol)` triggering refactorization.
const DRIFT_FACTOR: f64 = 100.0;

/// Matrix scaling strategy applied before constructing the working tableau.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ScalingMode {
    /// Leave matrix coefficients unscaled.
    Off,
    /// Apply deterministic dyadic row and column equilibration.
    #[default]
    Equilibrate,
}

/// Column or row pricing strategy used by simplex iterations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PricingMode {
    /// Standard Dantzig most-violated reduced cost or infeasibility rule.
    Dantzig,
    /// Exact steepest-edge norm normalization.
    #[default]
    SteepestEdge,
    /// Approximate Devex reference-framework normalization.
    Devex,
}

/// Presolve level applied by top-level [`crate::solve()`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PresolveMode {
    /// Skip presolve and solve the input model directly.
    Off,
    /// Run exact presolve reductions before solving.
    #[default]
    Auto,
}

/// Concrete LP engine implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EngineKind {
    /// Dual simplex with bound flipping and ratio tests.
    Dual,
    /// Primal simplex (Phase I / Phase II).
    Primal,
    /// Active-column-mask sifting for wide models.
    Sifting,
    /// Homogeneous self-dual interior-point barrier followed by crossover.
    Barrier,
}

/// Algorithm selection strategy for solving a linear program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SolveStrategy {
    /// Automatically choose concurrent or single-engine execution based on worker count and shape.
    #[default]
    Auto,
    /// Run a specific LP engine explicitly.
    Explicit(EngineKind),
    /// Run a deterministic multi-worker concurrent LP race.
    Concurrent,
}

/// Validated thresholds controlling when the basis LU factorization is rebuilt from scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RefactorLimits {
    max_etas: NonZeroU32,
    max_fill_ratio: GeOneF64,
}

impl RefactorLimits {
    /// Creates refactorization limits guaranteed valid by type construction.
    #[must_use]
    pub const fn new(max_etas: NonZeroU32, max_fill_ratio: GeOneF64) -> RefactorLimits {
        RefactorLimits {
            max_etas,
            max_fill_ratio,
        }
    }

    /// Returns the maximum eta updates allowed before refactorizing (`>= 1`).
    #[must_use]
    pub const fn max_etas(&self) -> NonZeroU32 {
        self.max_etas
    }

    /// Returns the maximum allowed fill growth ratio over fresh LU (`>= 1.0`).
    #[must_use]
    pub const fn max_fill_ratio(&self) -> GeOneF64 {
        self.max_fill_ratio
    }
}

impl Default for RefactorLimits {
    fn default() -> RefactorLimits {
        let max_fill_ratio = match GeOneF64::new(DEFAULT_MAX_FILL_RATIO.get()) {
            Ok(valid) => valid,
            Err(_) => GeOneF64::ONE,
        };
        RefactorLimits {
            max_etas: DEFAULT_MAX_ETAS,
            max_fill_ratio,
        }
    }
}

/// Reason a basis LU factorization should be rebuilt from scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RefactorReason {
    /// Forrest-Tomlin eta count reached the configured limit.
    EtaLimit {
        /// Applied eta count.
        count: usize,
        /// Configured upper bound.
        max: u32,
    },
    /// Updated nonzero fill ratio exceeded the configured threshold.
    FillRatio {
        /// Observed fill growth ratio.
        ratio: FiniteF64,
        /// Configured upper bound.
        max: FiniteF64,
    },
    /// Primal or dual solve residual exceeded the acceptable drift limit.
    NumericalDrift {
        /// Observed residual magnitude.
        residual: FiniteF64,
        /// Configured drift limit.
        limit: FiniteF64,
    },
    /// Incremental eta update encountered a near-singular or unstable pivot.
    SingularUpdate,
}

/// Evaluates whether the active basis factorization should be rebuilt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RefactorTrigger {
    limits: RefactorLimits,
    drift_limit: FiniteF64,
}

impl RefactorTrigger {
    /// Creates a trigger enforcing `limits` and residual drift ceiling `drift_limit`.
    #[must_use]
    pub(crate) const fn new(limits: RefactorLimits, drift_limit: FiniteF64) -> RefactorTrigger {
        RefactorTrigger {
            limits,
            drift_limit,
        }
    }

    /// Returns the highest-priority [`RefactorReason`] triggered by the given metrics.
    ///
    /// Any non-finite `residual` or `fill_ratio` returns [`RefactorReason::SingularUpdate`]
    /// rather than substituting a finite limit.
    #[must_use]
    pub(crate) fn check(
        &self,
        eta_count: usize,
        fill_ratio: f64,
        residual: f64,
    ) -> Option<RefactorReason> {
        let (Ok(finite_residual), Ok(finite_fill)) =
            (FiniteF64::new(residual), FiniteF64::new(fill_ratio))
        else {
            return Some(RefactorReason::SingularUpdate);
        };
        if finite_residual
            .get()
            .total_cmp(&self.drift_limit.get())
            .is_gt()
        {
            return Some(RefactorReason::NumericalDrift {
                residual: finite_residual,
                limit: self.drift_limit,
            });
        }
        let max_etas = self.limits.max_etas().get();
        if milp_core::util::usize_to_u64(eta_count) >= u64::from(max_etas) {
            return Some(RefactorReason::EtaLimit {
                count: eta_count,
                max: max_etas,
            });
        }
        if finite_fill
            .get()
            .total_cmp(&self.limits.max_fill_ratio().get())
            .is_gt()
        {
            return Some(RefactorReason::FillRatio {
                ratio: finite_fill,
                max: self.limits.max_fill_ratio().as_finite(),
            });
        }
        None
    }
}

/// Base primal, dual, zero-drop, pivot, and residual-drift tolerances.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Tolerances {
    primal: FiniteF64,
    dual: FiniteF64,
    zero: FiniteF64,
    pivot: FiniteF64,
    drift: FiniteF64,
}

/// Factorization and pricing stability knobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct StabilityTuning {
    markowitz_tol: FiniteF64,
    growth_limit: FiniteF64,
    min_edge_weight: FiniteF64,
    refactor: RefactorLimits,
}

/// Strategy, presolve, scaling, and pricing mode selections.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PolicyModes {
    strategy: SolveStrategy,
    presolve: PresolveMode,
    scaling: ScalingMode,
    pricing: PricingMode,
}

/// Unified numerical tolerance value object shared across all simplex engines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Numerics {
    tols: Tolerances,
    tuning: StabilityTuning,
}

impl Numerics {
    /// Returns the base primal feasibility tolerance.
    #[must_use]
    pub const fn primal_tol(&self) -> FiniteF64 {
        self.tols.primal
    }

    /// Returns the base dual feasibility tolerance.
    #[must_use]
    pub const fn dual_tol(&self) -> FiniteF64 {
        self.tols.dual
    }

    /// Returns the numerical zero drop tolerance.
    #[must_use]
    pub const fn zero_tol(&self) -> FiniteF64 {
        self.tols.zero
    }

    /// Returns the minimum accepted pivot magnitude.
    #[must_use]
    pub const fn pivot_tol(&self) -> FiniteF64 {
        self.tols.pivot
    }

    /// Returns the Markowitz threshold factor in `(0.0, 1.0]`.
    #[must_use]
    pub const fn markowitz_tol(&self) -> FiniteF64 {
        self.tuning.markowitz_tol
    }

    /// Returns the maximum permitted LU element growth factor (`> 1.0`).
    #[must_use]
    pub const fn growth_limit(&self) -> FiniteF64 {
        self.tuning.growth_limit
    }

    /// Returns the strict positive edge-weight floor.
    #[must_use]
    pub const fn min_edge_weight(&self) -> FiniteF64 {
        self.tuning.min_edge_weight
    }

    /// Returns the residual drift threshold triggering refactorization.
    #[must_use]
    pub const fn drift_limit(&self) -> FiniteF64 {
        self.tols.drift
    }

    /// Returns the effective primal tolerance for a bound of magnitude `|bound|`.
    #[must_use]
    pub fn primal_tol_for(&self, bound: f64) -> f64 {
        self.tols.primal.get() + BOUND_ROUNDOFF * bound.abs()
    }

    /// Returns the effective dual tolerance for a column of scaled cost `cost`.
    #[must_use]
    pub fn dual_tol_for(&self, cost: f64) -> f64 {
        self.tols.dual.get() * (1.0 + cost.abs())
    }

    /// Returns the smallest usable pivot magnitude given largest candidate entry `largest`.
    #[must_use]
    pub fn pivot_floor(&self, largest: f64) -> f64 {
        f64_max(PIVOT_AGREEMENT * largest, self.tols.pivot.get())
    }

    /// Checks whether two computations of a pivot element are finite, share strict sign,
    /// and agree within `1e-7` relative error.
    #[must_use]
    pub fn pivots_agree(a: f64, b: f64) -> bool {
        if !a.is_finite() || !b.is_finite() {
            return false;
        }
        if (a * b).total_cmp(&0.0).is_le() {
            return false;
        }
        let scale = f64_max(a.abs(), b.abs());
        (a - b).abs().total_cmp(&(PIVOT_AGREEMENT * scale)).is_le()
    }

    /// Constructs the [`RefactorTrigger`] associated with these numerical parameters.
    #[must_use]
    pub(crate) const fn refactor_trigger(&self) -> RefactorTrigger {
        RefactorTrigger::new(self.tuning.refactor, self.tols.drift)
    }
}

/// Valid-by-construction configuration governing a simplex solve.
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical type name required at crate::policy"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SimplexPolicy {
    numerics: Numerics,
    modes: PolicyModes,
}

impl SimplexPolicy {
    /// Returns a fresh [`SimplexPolicyBuilder`] initialized with defaults.
    #[must_use]
    pub fn builder() -> SimplexPolicyBuilder {
        SimplexPolicyBuilder::new()
    }

    /// Returns the unified [`Numerics`] value object.
    #[must_use]
    pub const fn numerics(&self) -> &Numerics {
        &self.numerics
    }

    /// Returns the primal feasibility tolerance.
    #[must_use]
    pub const fn primal_tol(&self) -> FiniteF64 {
        self.numerics.tols.primal
    }

    /// Returns the dual feasibility tolerance.
    #[must_use]
    pub const fn dual_tol(&self) -> FiniteF64 {
        self.numerics.tols.dual
    }

    /// Returns the numerical zero drop tolerance.
    #[must_use]
    pub const fn zero_tol(&self) -> FiniteF64 {
        self.numerics.tols.zero
    }

    /// Returns the minimum accepted pivot magnitude.
    #[must_use]
    pub const fn pivot_tol(&self) -> FiniteF64 {
        self.numerics.tols.pivot
    }

    /// Returns the Markowitz threshold factor in `(0.0, 1.0]`.
    #[must_use]
    pub const fn markowitz_tol(&self) -> FiniteF64 {
        self.numerics.tuning.markowitz_tol
    }

    /// Returns the maximum permitted LU element growth factor (`> 1.0`).
    #[must_use]
    pub const fn growth_limit(&self) -> FiniteF64 {
        self.numerics.tuning.growth_limit
    }

    /// Returns the lower floor applied to steepest-edge and Devex weights (`> 0.0`).
    #[must_use]
    pub const fn min_edge_weight(&self) -> FiniteF64 {
        self.numerics.tuning.min_edge_weight
    }

    /// Returns the algorithm selection strategy.
    #[must_use]
    pub const fn strategy(&self) -> SolveStrategy {
        self.modes.strategy
    }

    /// Returns the presolve mode applied by [`crate::solve()`].
    #[must_use]
    pub const fn presolve(&self) -> PresolveMode {
        self.modes.presolve
    }

    /// Returns the matrix scaling mode.
    #[must_use]
    pub const fn scaling(&self) -> ScalingMode {
        self.modes.scaling
    }

    /// Returns the pricing strategy.
    #[must_use]
    pub const fn pricing(&self) -> PricingMode {
        self.modes.pricing
    }

    /// Returns the basis refactorization limits.
    #[must_use]
    pub const fn refactor(&self) -> RefactorLimits {
        self.numerics.tuning.refactor
    }

    /// Returns a copy with `strategy` updated.
    #[must_use]
    pub const fn with_strategy(mut self, strategy: SolveStrategy) -> SimplexPolicy {
        self.modes.strategy = strategy;
        self
    }

    /// Returns a copy with `mode` presolve updated.
    #[must_use]
    pub const fn with_presolve(mut self, mode: PresolveMode) -> SimplexPolicy {
        self.modes.presolve = mode;
        self
    }

    /// Returns a copy with `mode` scaling updated.
    #[must_use]
    pub const fn with_scaling(mut self, mode: ScalingMode) -> SimplexPolicy {
        self.modes.scaling = mode;
        self
    }

    /// Returns a copy with `mode` pricing updated.
    #[must_use]
    pub const fn with_pricing(mut self, mode: PricingMode) -> SimplexPolicy {
        self.modes.pricing = mode;
        self
    }

    /// Returns a copy with `limits` refactorization thresholds updated.
    #[must_use]
    pub const fn with_refactor(mut self, limits: RefactorLimits) -> SimplexPolicy {
        self.numerics.tuning.refactor = limits;
        self
    }
}

impl Default for SimplexPolicy {
    fn default() -> SimplexPolicy {
        let drift_raw = f64_max(DEFAULT_PRIMAL_TOL.get(), DEFAULT_DUAL_TOL.get()) * DRIFT_FACTOR;
        let drift = FiniteF64::new(drift_raw).unwrap_or(FiniteF64::ONE);
        SimplexPolicy {
            numerics: Numerics {
                tols: Tolerances {
                    primal: DEFAULT_PRIMAL_TOL,
                    dual: DEFAULT_DUAL_TOL,
                    zero: DEFAULT_ZERO_TOL,
                    pivot: DEFAULT_PIVOT_TOL,
                    drift,
                },
                tuning: StabilityTuning {
                    markowitz_tol: DEFAULT_MARKOWITZ_TOL,
                    growth_limit: DEFAULT_GROWTH_LIMIT,
                    min_edge_weight: DEFAULT_MIN_EDGE_WEIGHT,
                    refactor: RefactorLimits::default(),
                },
            },
            modes: PolicyModes {
                strategy: SolveStrategy::default(),
                presolve: PresolveMode::default(),
                scaling: ScalingMode::default(),
                pricing: PricingMode::default(),
            },
        }
    }
}

/// Builder validating all [`SimplexPolicy`] fields and cross-field ordering once at
/// [`SimplexPolicyBuilder::build`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SimplexPolicyBuilder {
    tols: Tolerances,
    tuning: StabilityTuning,
    modes: PolicyModes,
}

impl SimplexPolicyBuilder {
    /// Creates a policy builder initialized to solver defaults.
    #[must_use]
    pub fn new() -> SimplexPolicyBuilder {
        let defaults = SimplexPolicy::default();
        SimplexPolicyBuilder {
            tols: defaults.numerics.tols,
            tuning: defaults.numerics.tuning,
            modes: defaults.modes,
        }
    }

    /// Sets the primal feasibility tolerance.
    #[must_use]
    pub const fn primal_tol(mut self, value: FiniteF64) -> SimplexPolicyBuilder {
        self.tols.primal = value;
        self
    }

    /// Sets the dual feasibility tolerance.
    #[must_use]
    pub const fn dual_tol(mut self, value: FiniteF64) -> SimplexPolicyBuilder {
        self.tols.dual = value;
        self
    }

    /// Sets the numerical zero drop tolerance.
    #[must_use]
    pub const fn zero_tol(mut self, value: FiniteF64) -> SimplexPolicyBuilder {
        self.tols.zero = value;
        self
    }

    /// Sets the minimum acceptable pivot tolerance.
    #[must_use]
    pub const fn pivot_tol(mut self, value: FiniteF64) -> SimplexPolicyBuilder {
        self.tols.pivot = value;
        self
    }

    /// Sets the Markowitz pivot threshold.
    #[must_use]
    pub const fn markowitz_tol(mut self, value: FiniteF64) -> SimplexPolicyBuilder {
        self.tuning.markowitz_tol = value;
        self
    }

    /// Sets the LU element growth limit.
    #[must_use]
    pub const fn growth_limit(mut self, value: FiniteF64) -> SimplexPolicyBuilder {
        self.tuning.growth_limit = value;
        self
    }

    /// Sets the minimum pricing edge weight floor.
    #[must_use]
    pub const fn min_edge_weight(mut self, value: FiniteF64) -> SimplexPolicyBuilder {
        self.tuning.min_edge_weight = value;
        self
    }

    /// Sets the basis refactorization limits.
    #[must_use]
    pub const fn refactor(mut self, limits: RefactorLimits) -> SimplexPolicyBuilder {
        self.tuning.refactor = limits;
        self
    }

    /// Sets the algorithm selection strategy.
    #[must_use]
    pub const fn strategy(mut self, strategy: SolveStrategy) -> SimplexPolicyBuilder {
        self.modes.strategy = strategy;
        self
    }

    /// Sets the presolve mode.
    #[must_use]
    pub const fn presolve(mut self, mode: PresolveMode) -> SimplexPolicyBuilder {
        self.modes.presolve = mode;
        self
    }

    /// Sets the scaling mode.
    #[must_use]
    pub const fn scaling(mut self, mode: ScalingMode) -> SimplexPolicyBuilder {
        self.modes.scaling = mode;
        self
    }

    /// Sets the pricing mode.
    #[must_use]
    pub const fn pricing(mut self, mode: PricingMode) -> SimplexPolicyBuilder {
        self.modes.pricing = mode;
        self
    }

    /// Validates all fields and cross-field ordering (`zero_tol <= pivot_tol < primal_tol/dual_tol`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolicy`] on the first out-of-range or inconsistent field.
    pub fn build(self) -> Result<SimplexPolicy, Error> {
        Self::check_open_unit(PolicyField::PrimalTol, self.tols.primal)?;
        Self::check_open_unit(PolicyField::DualTol, self.tols.dual)?;
        Self::check_open_unit(PolicyField::ZeroTol, self.tols.zero)?;
        Self::check_open_unit(PolicyField::PivotTol, self.tols.pivot)?;
        if self.tuning.markowitz_tol <= FiniteF64::ZERO
            || self.tuning.markowitz_tol > FiniteF64::ONE
        {
            return Err(Error::InvalidPolicy {
                field: PolicyField::MarkowitzTol,
            });
        }
        if self.tuning.growth_limit <= FiniteF64::ONE {
            return Err(Error::InvalidPolicy {
                field: PolicyField::GrowthLimit,
            });
        }
        if self.tuning.min_edge_weight <= FiniteF64::ZERO {
            return Err(Error::InvalidPolicy {
                field: PolicyField::MinEdgeWeight,
            });
        }
        if self.tols.zero > self.tols.pivot {
            return Err(Error::InvalidPolicy {
                field: PolicyField::ZeroTol,
            });
        }
        if self.tols.pivot >= self.tols.primal {
            return Err(Error::InvalidPolicy {
                field: PolicyField::PrimalTol,
            });
        }
        if self.tols.pivot >= self.tols.dual {
            return Err(Error::InvalidPolicy {
                field: PolicyField::DualTol,
            });
        }
        let drift_raw = f64_max(self.tols.primal.get(), self.tols.dual.get()) * DRIFT_FACTOR;
        let drift = FiniteF64::new(drift_raw).unwrap_or(FiniteF64::ONE);
        Ok(SimplexPolicy {
            numerics: Numerics {
                tols: Tolerances { drift, ..self.tols },
                tuning: self.tuning,
            },
            modes: self.modes,
        })
    }
    fn check_open_unit(field: PolicyField, value: FiniteF64) -> Result<(), Error> {
        if value <= FiniteF64::ZERO || value >= FiniteF64::ONE {
            Err(Error::InvalidPolicy { field })
        } else {
            Ok(())
        }
    }
}

impl Default for SimplexPolicyBuilder {
    fn default() -> SimplexPolicyBuilder {
        SimplexPolicyBuilder::new()
    }
}

#[cfg(test)]
mod tests;
