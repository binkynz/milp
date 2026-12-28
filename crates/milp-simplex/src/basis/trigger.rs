//! Deterministic basis refactorization trigger policy and reason classification.

use milp_core::units::FiniteF64;

use crate::policy::RefactorLimits;

/// Reason a basis LU factorization should be rebuilt from scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RefactorReason {
    /// No factorization has been built yet.
    Initial,
    /// Forrest-Tomlin eta count reached the configured limit.
    EtaLimit {
        /// Applied eta count.
        count: u32,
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
    /// Explicit caller-requested refactorization.
    Requested,
}

/// Evaluates whether the active basis factorization should be rebuilt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RefactorTrigger {
    limits: RefactorLimits,
    drift_limit: FiniteF64,
}

impl RefactorTrigger {
    /// Creates a trigger enforcing `limits` and residual drift ceiling `drift_limit`.
    #[must_use]
    pub const fn new(limits: RefactorLimits, drift_limit: FiniteF64) -> RefactorTrigger {
        RefactorTrigger {
            limits,
            drift_limit,
        }
    }

    /// Returns the configured [`RefactorLimits`].
    #[must_use]
    pub const fn limits(&self) -> RefactorLimits {
        self.limits
    }

    /// Returns the configured residual drift threshold.
    #[must_use]
    pub const fn drift_limit(&self) -> FiniteF64 {
        self.drift_limit
    }

    /// Returns the highest-priority [`RefactorReason`] triggered by the given metrics.
    #[must_use]
    pub fn check(&self, eta_count: u32, fill_ratio: f64, residual: f64) -> Option<RefactorReason> {
        if residual.total_cmp(&self.drift_limit.get()).is_gt() {
            let finite = FiniteF64::new(residual).unwrap_or(self.drift_limit);
            return Some(RefactorReason::NumericalDrift {
                residual: finite,
                limit: self.drift_limit,
            });
        }
        if eta_count >= self.limits.max_etas {
            return Some(RefactorReason::EtaLimit {
                count: eta_count,
                max: self.limits.max_etas,
            });
        }
        if fill_ratio
            .total_cmp(&self.limits.max_fill_ratio.get())
            .is_gt()
        {
            let finite = FiniteF64::new(fill_ratio).unwrap_or(self.limits.max_fill_ratio);
            return Some(RefactorReason::FillRatio {
                ratio: finite,
                max: self.limits.max_fill_ratio,
            });
        }
        None
    }
}
