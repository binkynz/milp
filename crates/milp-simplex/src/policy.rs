//! Validated simplex solver policy using totally ordered [`FiniteF64`] tolerances.
//!
//! Keeps configuration intentionally minimal: scaling mode, pricing rule,
//! refactorization limits, iteration cap, and core numerical tolerances.

use milp_core::units::{FiniteF64, finite_f64};

use crate::error::Error;

const DEFAULT_PRIMAL_TOL: FiniteF64 = finite_f64!(1e-7);
const DEFAULT_DUAL_TOL: FiniteF64 = finite_f64!(1e-7);
const DEFAULT_ZERO_TOL: FiniteF64 = finite_f64!(1e-12);
const DEFAULT_PIVOT_TOL: FiniteF64 = finite_f64!(1e-8);
const DEFAULT_MARKOWITZ_TOL: FiniteF64 = finite_f64!(0.1);
const DEFAULT_GROWTH_LIMIT: FiniteF64 = finite_f64!(1e8);
const DEFAULT_MIN_EDGE_WEIGHT: FiniteF64 = finite_f64!(1e-4);
const DEFAULT_MAX_FILL_RATIO: FiniteF64 = finite_f64!(2.0);
const DEFAULT_MAX_ETAS: u32 = 100;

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

/// Thresholds controlling when the basis LU factorization is rebuilt from scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RefactorLimits {
    /// Maximum number of eta updates allowed before refactorizing (`>= 1`).
    pub max_etas: u32,
    /// Maximum allowed growth ratio of updated nonzeros over fresh LU (`>= 1.0`).
    pub max_fill_ratio: FiniteF64,
}

impl RefactorLimits {
    /// Validates refactorization thresholds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolicy`] if `max_etas == 0` or `max_fill_ratio < 1.0`.
    pub fn validate(&self) -> Result<(), Error> {
        if self.max_etas == 0 {
            return Err(Error::InvalidPolicy {
                field: "refactor.max_etas",
            });
        }
        if self.max_fill_ratio < FiniteF64::ONE {
            return Err(Error::InvalidPolicy {
                field: "refactor.max_fill_ratio",
            });
        }
        Ok(())
    }
}

impl Default for RefactorLimits {
    fn default() -> RefactorLimits {
        RefactorLimits {
            max_etas: DEFAULT_MAX_ETAS,
            max_fill_ratio: DEFAULT_MAX_FILL_RATIO,
        }
    }
}

/// Algorithm selection strategy for solving a linear program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Method {
    /// Automatically choose among dual simplex, primal simplex, sifting, and barrier.
    #[default]
    Auto,
    /// Dual simplex with bound flipping and ratio tests.
    Dual,
    /// Primal simplex (Phase I / Phase II).
    Primal,
    /// Column-generation sifting for wide models.
    Sifting,
    /// Homogeneous self-dual interior-point barrier followed by crossover.
    Barrier,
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

/// Validated configuration governing a simplex solve.
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical type name required at crate::policy"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SimplexPolicy {
    primal_tol: FiniteF64,
    dual_tol: FiniteF64,
    zero_tol: FiniteF64,
    pivot_tol: FiniteF64,
    markowitz_tol: FiniteF64,
    growth_limit: FiniteF64,
    min_edge_weight: FiniteF64,
    method: Method,
    presolve: PresolveMode,
    scaling: ScalingMode,
    pricing: PricingMode,
    refactor: RefactorLimits,
    max_iterations: Option<u64>,
}

impl SimplexPolicy {
    /// Returns the primal feasibility tolerance.
    #[must_use]
    pub const fn primal_tol(&self) -> FiniteF64 {
        self.primal_tol
    }

    /// Returns the dual feasibility tolerance.
    #[must_use]
    pub const fn dual_tol(&self) -> FiniteF64 {
        self.dual_tol
    }

    /// Returns the numerical zero drop tolerance.
    #[must_use]
    pub const fn zero_tol(&self) -> FiniteF64 {
        self.zero_tol
    }

    /// Returns the minimum accepted pivot magnitude.
    #[must_use]
    pub const fn pivot_tol(&self) -> FiniteF64 {
        self.pivot_tol
    }

    /// Returns the Markowitz threshold factor in `(0.0, 1.0]`.
    #[must_use]
    pub const fn markowitz_tol(&self) -> FiniteF64 {
        self.markowitz_tol
    }

    /// Returns the maximum permitted LU element growth factor (`> 1.0`).
    #[must_use]
    pub const fn growth_limit(&self) -> FiniteF64 {
        self.growth_limit
    }

    /// Returns the lower floor applied to steepest-edge and Devex weights (`> 0.0`).
    #[must_use]
    pub const fn min_edge_weight(&self) -> FiniteF64 {
        self.min_edge_weight
    }

    /// Returns the algorithm selection strategy.
    #[must_use]
    pub const fn method(&self) -> Method {
        self.method
    }

    /// Returns the presolve mode applied by [`crate::solve()`].
    #[must_use]
    pub const fn presolve(&self) -> PresolveMode {
        self.presolve
    }

    /// Returns the matrix scaling mode.
    #[must_use]
    pub const fn scaling(&self) -> ScalingMode {
        self.scaling
    }

    /// Returns the pricing strategy.
    #[must_use]
    pub const fn pricing(&self) -> PricingMode {
        self.pricing
    }

    /// Returns the basis refactorization limits.
    #[must_use]
    pub const fn refactor(&self) -> RefactorLimits {
        self.refactor
    }

    /// Returns the optional simplex iteration cap.
    #[must_use]
    pub const fn max_iterations(&self) -> Option<u64> {
        self.max_iterations
    }

    /// Sets the primal feasibility tolerance.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolicy`] unless `0.0 < value < 1.0`.
    pub fn with_primal_tol(mut self, value: FiniteF64) -> Result<SimplexPolicy, Error> {
        check_open_unit("primal_tol", value)?;
        self.primal_tol = value;
        Ok(self)
    }

    /// Sets the dual feasibility tolerance.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolicy`] unless `0.0 < value < 1.0`.
    pub fn with_dual_tol(mut self, value: FiniteF64) -> Result<SimplexPolicy, Error> {
        check_open_unit("dual_tol", value)?;
        self.dual_tol = value;
        Ok(self)
    }

    /// Sets the numerical zero tolerance.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolicy`] unless `0.0 < value < 1.0`.
    pub fn with_zero_tol(mut self, value: FiniteF64) -> Result<SimplexPolicy, Error> {
        check_open_unit("zero_tol", value)?;
        self.zero_tol = value;
        Ok(self)
    }

    /// Sets the minimum acceptable pivot tolerance.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolicy`] unless `0.0 < value < 1.0`.
    pub fn with_pivot_tol(mut self, value: FiniteF64) -> Result<SimplexPolicy, Error> {
        check_open_unit("pivot_tol", value)?;
        self.pivot_tol = value;
        Ok(self)
    }

    /// Sets the Markowitz pivot threshold.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolicy`] unless `0.0 < value <= 1.0`.
    pub fn with_markowitz_tol(mut self, value: FiniteF64) -> Result<SimplexPolicy, Error> {
        if value <= FiniteF64::ZERO || value > FiniteF64::ONE {
            return Err(Error::InvalidPolicy {
                field: "markowitz_tol",
            });
        }
        self.markowitz_tol = value;
        Ok(self)
    }

    /// Sets the LU growth limit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolicy`] unless `value > 1.0`.
    pub fn with_growth_limit(mut self, value: FiniteF64) -> Result<SimplexPolicy, Error> {
        if value <= FiniteF64::ONE {
            return Err(Error::InvalidPolicy {
                field: "growth_limit",
            });
        }
        self.growth_limit = value;
        Ok(self)
    }

    /// Sets the minimum pricing edge weight floor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolicy`] unless `value > 0.0`.
    pub fn with_min_edge_weight(mut self, value: FiniteF64) -> Result<SimplexPolicy, Error> {
        if value <= FiniteF64::ZERO {
            return Err(Error::InvalidPolicy {
                field: "min_edge_weight",
            });
        }
        self.min_edge_weight = value;
        Ok(self)
    }

    /// Sets the algorithm selection strategy.
    #[must_use]
    pub const fn with_method(mut self, method: Method) -> SimplexPolicy {
        self.method = method;
        self
    }

    /// Sets the presolve mode applied by [`crate::solve()`].
    #[must_use]
    pub const fn with_presolve(mut self, mode: PresolveMode) -> SimplexPolicy {
        self.presolve = mode;
        self
    }

    /// Sets the matrix scaling mode.
    #[must_use]
    pub const fn with_scaling(mut self, mode: ScalingMode) -> SimplexPolicy {
        self.scaling = mode;
        self
    }

    /// Sets the pricing strategy.
    #[must_use]
    pub const fn with_pricing(mut self, mode: PricingMode) -> SimplexPolicy {
        self.pricing = mode;
        self
    }

    /// Sets the basis refactorization limits.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolicy`] if `limits` fails validation.
    pub fn with_refactor(mut self, limits: RefactorLimits) -> Result<SimplexPolicy, Error> {
        limits.validate()?;
        self.refactor = limits;
        Ok(self)
    }

    /// Sets the optional simplex iteration cap.
    #[must_use]
    pub const fn with_max_iterations(mut self, limit: Option<u64>) -> SimplexPolicy {
        self.max_iterations = limit;
        self
    }

    /// Validates all fields and cross-field ordering invariants.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolicy`] on the first out-of-range or inconsistent field.
    pub fn validate(&self) -> Result<(), Error> {
        check_open_unit("primal_tol", self.primal_tol)?;
        check_open_unit("dual_tol", self.dual_tol)?;
        check_open_unit("zero_tol", self.zero_tol)?;
        check_open_unit("pivot_tol", self.pivot_tol)?;
        if self.markowitz_tol <= FiniteF64::ZERO || self.markowitz_tol > FiniteF64::ONE {
            return Err(Error::InvalidPolicy {
                field: "markowitz_tol",
            });
        }
        if self.growth_limit <= FiniteF64::ONE {
            return Err(Error::InvalidPolicy {
                field: "growth_limit",
            });
        }
        if self.min_edge_weight <= FiniteF64::ZERO {
            return Err(Error::InvalidPolicy {
                field: "min_edge_weight",
            });
        }
        if self.zero_tol > self.pivot_tol {
            return Err(Error::InvalidPolicy { field: "zero_tol" });
        }
        if self.zero_tol >= self.primal_tol {
            return Err(Error::InvalidPolicy {
                field: "primal_tol",
            });
        }
        if self.zero_tol >= self.dual_tol {
            return Err(Error::InvalidPolicy { field: "dual_tol" });
        }
        self.refactor.validate()
    }
}

impl Default for SimplexPolicy {
    fn default() -> SimplexPolicy {
        SimplexPolicy {
            primal_tol: DEFAULT_PRIMAL_TOL,
            dual_tol: DEFAULT_DUAL_TOL,
            zero_tol: DEFAULT_ZERO_TOL,
            pivot_tol: DEFAULT_PIVOT_TOL,
            markowitz_tol: DEFAULT_MARKOWITZ_TOL,
            growth_limit: DEFAULT_GROWTH_LIMIT,
            min_edge_weight: DEFAULT_MIN_EDGE_WEIGHT,
            method: Method::default(),
            presolve: PresolveMode::default(),
            scaling: ScalingMode::default(),
            pricing: PricingMode::default(),
            refactor: RefactorLimits::default(),
            max_iterations: None,
        }
    }
}

fn check_open_unit(field: &'static str, value: FiniteF64) -> Result<(), Error> {
    if value <= FiniteF64::ZERO || value >= FiniteF64::ONE {
        Err(Error::InvalidPolicy { field })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests;
