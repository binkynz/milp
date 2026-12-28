//! Structured crate-level error enum for `milp-simplex`.
//!
//! All fallible operations across the simplex engine report [`Error`] directly using
//! closed discriminant enums ([`TableKind`], [`Stage`], [`CertFailure`], [`PolicyField`])
//! so variants stay compact, `Copy`, and free of raw string payloads.
//! [`Error::Invariant`] is reserved strictly for impossible internal bugs and never used
//! for capacity limits, invalid inputs, or singular bases.

use std::fmt;

use milp_core::index::Key;

/// Closed set of dense tables and index spaces bounded by `u32::MAX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TableKind {
    /// Generic dense index table.
    IndexTable,
    /// Compressed sparse line table.
    Lines,
    /// Compressed sparse nonzero storage.
    Nonzeros,
    /// Partial index-space map.
    SpaceMap,
    /// Problem column table.
    Columns,
    /// Problem row table.
    Rows,
    /// Problem objective table.
    Objectives,
    /// Certificate fact table.
    Facts,
    /// Level hold stack.
    Holds,
    /// Model structural variables.
    ModelVars,
    /// Model constraint rows.
    ModelRows,
    /// Simplex extended columns.
    StateCols,
    /// Simplex row buffers.
    StateRows,
    /// Factorization matrix dimension.
    FactorDim,
    /// Factorization row permutation or row list.
    FactorRows,
    /// Factorization column permutation or column list.
    FactorCols,
    /// Factorization elimination steps.
    FactorSteps,
    /// Factorization triangular order.
    FactorOrder,
    /// Forrest-Tomlin eta stack.
    FactorEtas,
    /// Dual simplex scratch rows.
    DualRows,
    /// Dual simplex scratch columns.
    DualCols,
    /// Primal simplex scratch rows.
    PrimalRows,
    /// Primal simplex scratch columns.
    PrimalCols,
    /// Crossover scratch rows.
    CrossoverRows,
    /// Crossover scratch columns.
    CrossoverCols,
    /// Sifting subset variables.
    SiftingVars,
    /// Barrier standard-form rows.
    BarrierRows,
    /// Barrier elimination steps.
    BarrierSteps,
}

impl TableKind {
    /// Returns the stable lowercase label for this table kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            TableKind::IndexTable => "index table",
            TableKind::Lines => "lines",
            TableKind::Nonzeros => "nonzeros",
            TableKind::SpaceMap => "space map",
            TableKind::Columns => "columns",
            TableKind::Rows => "rows",
            TableKind::Objectives => "objectives",
            TableKind::Facts => "facts",
            TableKind::Holds => "holds",
            TableKind::ModelVars => "model.vars",
            TableKind::ModelRows => "model.rows",
            TableKind::StateCols => "state.cols",
            TableKind::StateRows => "state.rows",
            TableKind::FactorDim => "factor.dim",
            TableKind::FactorRows => "factor.rows",
            TableKind::FactorCols => "factor.cols",
            TableKind::FactorSteps => "factor.steps",
            TableKind::FactorOrder => "factor.order",
            TableKind::FactorEtas => "factor.etas",
            TableKind::DualRows => "dual.rows",
            TableKind::DualCols => "dual.cols",
            TableKind::PrimalRows => "primal.rows",
            TableKind::PrimalCols => "primal.cols",
            TableKind::CrossoverRows => "crossover.rows",
            TableKind::CrossoverCols => "crossover.cols",
            TableKind::SiftingVars => "sifting.vars",
            TableKind::BarrierRows => "barrier.rows",
            TableKind::BarrierSteps => "barrier.steps",
        }
    }

    /// Validates that `count` fits in `u32`, returning [`Error::CapacityExceeded`] otherwise.
    #[inline]
    pub(crate) fn checked_len(self, count: usize) -> Result<u32, Error> {
        u32::try_from(count).map_err(|_| Error::CapacityExceeded {
            kind: self,
            count,
            max: u32::MAX,
        })
    }

    /// Converts a `usize` slot index into typed key `K`, rejecting values above `u32::MAX`.
    #[inline]
    pub(crate) fn key_from_usize<K: Key>(self, index: usize) -> Result<K, Error> {
        K::try_from_usize(index).ok_or(Error::CapacityExceeded {
            kind: self,
            count: index,
            max: u32::MAX,
        })
    }
}

impl fmt::Display for TableKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl From<milp_core::index::TableKind> for TableKind {
    fn from(kind: milp_core::index::TableKind) -> TableKind {
        match kind {
            milp_core::index::TableKind::IndexTable => TableKind::IndexTable,
            milp_core::index::TableKind::Lines => TableKind::Lines,
            milp_core::index::TableKind::Nonzeros => TableKind::Nonzeros,
            milp_core::index::TableKind::SpaceMap => TableKind::SpaceMap,
            milp_core::index::TableKind::Columns => TableKind::Columns,
            milp_core::index::TableKind::Rows => TableKind::Rows,
            milp_core::index::TableKind::Objectives => TableKind::Objectives,
            milp_core::index::TableKind::Facts => TableKind::Facts,
            milp_core::index::TableKind::Holds => TableKind::Holds,
        }
    }
}

/// Closed set of solver stages that can report numerical failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage {
    /// LU input validation.
    LuInput,
    /// LU pivot inversion.
    LuPivot,
    /// LU element growth limit exceeded.
    LuGrowth,
    /// Forrest-Tomlin spike input.
    ForrestTomlinSpike,
    /// Forrest-Tomlin updated pivot inversion.
    ForrestTomlinPivot,
    /// Forrest-Tomlin eta multiplier generation.
    ForrestTomlinEta,
    /// Forward triangular solve input.
    FtranInput,
    /// Forward triangular solve output.
    FtranOutput,
    /// Transposed triangular solve input.
    BtranInput,
    /// Transposed triangular solve output.
    BtranOutput,
    /// Operation required a basis factorization that is absent.
    MissingFactor,
    /// Invalid partition pivot transition.
    PartitionPivot,
    /// Invalid nonbasic status assignment.
    PartitionStatus,
    /// Steepest-edge update pivot breakdown.
    SteepestEdgePivot,
    /// Devex update pivot breakdown.
    DevexPivot,
    /// Dual simplex primal value non-finite.
    DualPrimalValue,
    /// Dual simplex row pricing breakdown.
    DualPriceRow,
    /// Dual simplex reduced cost non-finite.
    DualReducedCost,
    /// Dual simplex ratio test breakdown.
    DualRatioTest,
    /// Dual simplex resting bound missing.
    DualRestingBound,
    /// Dual simplex exhausted logical basis resets.
    DualLogicalReset,
    /// Primal simplex reduced cost non-finite.
    PrimalReducedCost,
    /// Primal simplex entering bound travel non-finite.
    PrimalTravel,
    /// Primal simplex ratio test breakdown.
    PrimalRatio,
    /// Primal simplex exceeded round limit.
    PrimalRounds,
    /// Crossover point loading breakdown.
    CrossoverPoint,
    /// Crossover dual ratio breakdown.
    CrossoverDualRatio,
    /// Crossover primal ratio breakdown.
    CrossoverRatio,
    /// Sifting dual import breakdown.
    SiftingDuals,
    /// Sifting Farkas ray import breakdown.
    SiftingFarkas,
    /// Sifting pricing reduced cost breakdown.
    SiftingReducedCost,
    /// Barrier step length breakdown.
    BarrierStep,
    /// Barrier Cholesky factorization breakdown.
    BarrierFactor,
    /// Barrier positive divisor check failed.
    BarrierDivisor,
    /// Barrier condensed Newton solve breakdown.
    BarrierCondensed,
    /// Barrier linear solve breakdown.
    BarrierSolve,
    /// Barrier search direction breakdown.
    BarrierDirection,
    /// Barrier unscaled point recovery breakdown.
    BarrierRecover,
    /// Presolve reduction step failure.
    PresolveReduce,
    /// Presolve recovery step failure.
    PresolveRecovery,
    /// Top-level LP certification exhausted retries.
    LpCertification,
    /// Concurrent worker execution failed.
    ConcurrentExec,
}

impl Stage {
    /// Returns the stable lowercase label for this stage.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Stage::LuInput => "lu_input",
            Stage::LuPivot => "lu_pivot",
            Stage::LuGrowth => "lu_growth",
            Stage::ForrestTomlinSpike => "forrest_tomlin_spike",
            Stage::ForrestTomlinPivot => "forrest_tomlin_pivot",
            Stage::ForrestTomlinEta => "forrest_tomlin_eta",
            Stage::FtranInput => "ftran_input",
            Stage::FtranOutput => "ftran_output",
            Stage::BtranInput => "btran_input",
            Stage::BtranOutput => "btran_output",
            Stage::MissingFactor => "missing_factor",
            Stage::PartitionPivot => "partition_pivot",
            Stage::PartitionStatus => "partition_status",
            Stage::SteepestEdgePivot => "steepest_edge_pivot",
            Stage::DevexPivot => "devex_pivot",
            Stage::DualPrimalValue => "dual_primal_value",
            Stage::DualPriceRow => "dual_price_row",
            Stage::DualReducedCost => "dual_reduced_cost",
            Stage::DualRatioTest => "dual_ratio_test",
            Stage::DualRestingBound => "dual_resting_bound",
            Stage::DualLogicalReset => "dual_logical_reset",
            Stage::PrimalReducedCost => "primal_reduced_cost",
            Stage::PrimalTravel => "primal_travel",
            Stage::PrimalRatio => "primal_ratio",
            Stage::PrimalRounds => "primal_rounds",
            Stage::CrossoverPoint => "crossover_point",
            Stage::CrossoverDualRatio => "crossover_dual_ratio",
            Stage::CrossoverRatio => "crossover_ratio",
            Stage::SiftingDuals => "sifting_duals",
            Stage::SiftingFarkas => "sifting_farkas",
            Stage::SiftingReducedCost => "sifting_reduced_cost",
            Stage::BarrierStep => "barrier_step",
            Stage::BarrierFactor => "barrier_factor",
            Stage::BarrierDivisor => "barrier_divisor",
            Stage::BarrierCondensed => "barrier_condensed",
            Stage::BarrierSolve => "barrier_solve",
            Stage::BarrierDirection => "barrier_direction",
            Stage::BarrierRecover => "barrier_recover",
            Stage::PresolveReduce => "presolve_reduce",
            Stage::PresolveRecovery => "presolve_recovery",
            Stage::LpCertification => "lp_certification",
            Stage::ConcurrentExec => "concurrent_exec",
        }
    }
}

impl fmt::Display for Stage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Closed set of exact certificate verification failure reasons.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CertFailure {
    /// Primal feasibility violated.
    PrimalInfeasible,
    /// Dual feasibility violated.
    DualInfeasible,
    /// Duality gap is nonzero.
    NonzeroDualityGap,
    /// Re-verified optimality certificate no longer satisfies residuals.
    OptimalityMismatch,
    /// Re-verified certificate objective disagrees with stored objective.
    ObjectiveMismatch,
    /// Farkas multiplier has wrong sign for row bound interval.
    FarkasRowSign,
    /// Implied variable multiplier has wrong sign for column bound interval.
    FarkasVarSign,
    /// Farkas contradiction margin is not strictly positive.
    FarkasNonpositiveMargin,
    /// Re-verified Farkas margin disagrees with stored margin.
    FarkasMarginMismatch,
    /// Unbounded ray base point violates a column bound.
    RayBaseVarInfeasible,
    /// Unbounded ray base point violates a row bound.
    RayBaseRowInfeasible,
    /// Unbounded ray direction is identically zero.
    RayZeroDirection,
    /// Unbounded ray does not strictly improve the objective.
    RayNotImproving,
    /// Unbounded ray moves negatively against a finite lower bound.
    RayBlockedLower,
    /// Unbounded ray moves positively against a finite upper bound.
    RayBlockedUpper,
    /// Re-verified ray objective slope disagrees with stored slope.
    RayRateMismatch,
    /// Postsolve model digest did not match the supplied model.
    ModelDigestMismatch,
    /// Certificate failed validation when converting to `milp_core::proof`.
    BridgeConversion,
}

impl CertFailure {
    /// Returns the stable lowercase label for this certificate failure.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            CertFailure::PrimalInfeasible => "primal_infeasible",
            CertFailure::DualInfeasible => "dual_infeasible",
            CertFailure::NonzeroDualityGap => "nonzero_duality_gap",
            CertFailure::OptimalityMismatch => "optimality_mismatch",
            CertFailure::ObjectiveMismatch => "objective_mismatch",
            CertFailure::FarkasRowSign => "farkas_row_sign",
            CertFailure::FarkasVarSign => "farkas_var_sign",
            CertFailure::FarkasNonpositiveMargin => "farkas_nonpositive_margin",
            CertFailure::FarkasMarginMismatch => "farkas_margin_mismatch",
            CertFailure::RayBaseVarInfeasible => "ray_base_var_infeasible",
            CertFailure::RayBaseRowInfeasible => "ray_base_row_infeasible",
            CertFailure::RayZeroDirection => "ray_zero_direction",
            CertFailure::RayNotImproving => "ray_not_improving",
            CertFailure::RayBlockedLower => "ray_blocked_lower",
            CertFailure::RayBlockedUpper => "ray_blocked_upper",
            CertFailure::RayRateMismatch => "ray_rate_mismatch",
            CertFailure::ModelDigestMismatch => "model_digest_mismatch",
            CertFailure::BridgeConversion => "bridge_conversion",
        }
    }
}

impl fmt::Display for CertFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Closed set of simplex policy fields validated by [`crate::policy::SimplexPolicyBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PolicyField {
    /// Primal feasibility tolerance.
    PrimalTol,
    /// Dual feasibility tolerance.
    DualTol,
    /// Zero drop tolerance.
    ZeroTol,
    /// Minimum pivot magnitude tolerance.
    PivotTol,
    /// Markowitz pivot threshold.
    MarkowitzTol,
    /// Maximum LU growth ratio.
    GrowthLimit,
    /// Minimum pricing edge weight floor.
    MinEdgeWeight,
    /// Maximum Forrest-Tomlin etas between refactorizations.
    RefactorMaxEtas,
    /// Maximum LU fill growth ratio between refactorizations.
    RefactorMaxFillRatio,
}

impl PolicyField {
    /// Returns the stable lowercase label for this policy field.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            PolicyField::PrimalTol => "primal_tol",
            PolicyField::DualTol => "dual_tol",
            PolicyField::ZeroTol => "zero_tol",
            PolicyField::PivotTol => "pivot_tol",
            PolicyField::MarkowitzTol => "markowitz_tol",
            PolicyField::GrowthLimit => "growth_limit",
            PolicyField::MinEdgeWeight => "min_edge_weight",
            PolicyField::RefactorMaxEtas => "refactor.max_etas",
            PolicyField::RefactorMaxFillRatio => "refactor.max_fill_ratio",
        }
    }
}

impl fmt::Display for PolicyField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Errors produced by `milp-simplex` model construction, policy building,
/// basis operations, and exact certification.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum Error {
    /// Model contains no decision variables or no problem content.
    #[error("linear program model is empty")]
    EmptyModel,
    /// Array, index, or coordinate dimensions do not match the expected space.
    #[error("dimension or index space mismatch")]
    DimensionMismatch,
    /// Duplicate coordinate entry supplied where uniqueness is required.
    #[error("duplicate sparse entry")]
    DuplicateEntry,
    /// Bound endpoint is unsupported, violates `lower <= upper`, or failed restore checks.
    #[error("invalid bound interval")]
    InvalidBound,
    /// Coefficient value is unsupported (for example, `i64::MIN` or non-integer offset).
    #[error("invalid coefficient value")]
    InvalidCoefficient,
    /// Exact 384-bit rational arithmetic overflowed its fixed-width representation.
    #[error("exact 384-bit arithmetic overflow")]
    ExactOverflow,
    /// Dense table or sparse offset length exceeded `u32` addressing limits.
    #[error("capacity exceeded for {kind}: {count} > {max}")]
    CapacityExceeded {
        /// Table or storage container that overflowed.
        kind: TableKind,
        /// Requested element or index count.
        count: usize,
        /// Maximum representable `u32` bound.
        max: u32,
    },
    /// Basis matrix factorization failed to achieve full row rank.
    #[error("singular basis: rank {rank} of dimension {dim}")]
    SingularBasis {
        /// Number of linearly independent pivots found.
        rank: usize,
        /// Full row dimension of the basis matrix.
        dim: usize,
    },
    /// Numerical breakdown occurred during a floating-point simplex stage.
    #[error("numerical failure in stage {stage}")]
    NumericalFailure {
        /// Stage reporting the failure.
        stage: Stage,
    },
    /// Exact primal, dual, Farkas, or unbounded-ray certificate failed checks.
    #[error("invalid certificate: {reason}")]
    InvalidCertificate {
        /// Structured reason describing why verification failed.
        reason: CertFailure,
    },
    /// Policy parameter fell outside its valid domain or violated cross-field rules.
    #[error("invalid simplex policy field: {field}")]
    InvalidPolicy {
        /// Invalid policy field identifier.
        field: PolicyField,
    },
    /// Impossible internal invariant violation reported by `milp-core` or this crate.
    #[error(transparent)]
    Invariant(#[from] milp_core::InvariantError),
}

impl From<milp_core::index::CapacityError> for Error {
    fn from(err: milp_core::index::CapacityError) -> Error {
        Error::CapacityExceeded {
            kind: TableKind::from(err.kind),
            count: err.count,
            max: err.max,
        }
    }
}

impl From<milp_core::sparse::Error> for Error {
    fn from(err: milp_core::sparse::Error) -> Error {
        match err {
            milp_core::sparse::Error::Capacity(cap) => Error::from(cap),
            milp_core::sparse::Error::IndexOutOfRange { .. } | _ => Error::DimensionMismatch,
        }
    }
}

#[cfg(test)]
mod tests;
